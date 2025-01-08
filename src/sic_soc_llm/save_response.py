import logging
import os
import json
from datetime import datetime
from google.cloud import storage  # Install `google-cloud-storage` if not already

logger = logging.getLogger(__name__)


class SurveyResponseStore:
    def __init__(self, storage_type='local', local_path='./data', gcp_bucket_name=None):
        self.storage_type = storage_type
        self.local_path = local_path
        self.gcp_bucket_name = gcp_bucket_name
        if storage_type == 'gcp' and gcp_bucket_name is None:
            raise ValueError("GCP bucket name must be provided for GCP storage.")
        self.gcp_client = storage.Client() if storage_type == 'gcp' else None

    def _get_file_path(self, survey_name, user_name, date_str):
        return f"{survey_name}/{user_name}/{date_str}_results.json"

    def _load_existing_data(self, file_path):
        try:
            if self.storage_type == 'local':
                with open(file_path, 'r') as f:
                    return json.load(f)
            elif self.storage_type == 'gcp':
                bucket = self.gcp_client.bucket(self.gcp_bucket_name)
                blob = bucket.blob(file_path)
                if blob.exists():
                    return json.loads(blob.download_as_text())
            return {"survey_responses": []}  # Default structure if file doesn't exist
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return {"survey_responses": []}

    def _save_data(self, file_path, data):
        try:
            if self.storage_type == 'local':
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
                with open(file_path, 'w') as f:
                    json.dump(data, f, indent=4)
            elif self.storage_type == 'gcp':
                bucket = self.gcp_client.bucket(self.gcp_bucket_name)
                blob = bucket.blob(file_path)
                blob.upload_from_string(json.dumps(data, indent=4))
        except Exception as e:
            logger.error(f"Error saving data: {e}")

    def save_response(self, survey_name, user_name, response_data):
        date_str = datetime.now().strftime("%d-%m-%Y")

        # if the survey name contains a space, replace it with an underscore
        survey_name = survey_name.replace(" ", "_")

        file_path = self._get_file_path(survey_name, user_name, date_str)

        # Local file path for local storage
        local_file_path = (
            os.path.join(self.local_path, file_path)
            if self.storage_type == 'local'
            else file_path)

        # Load existing data
        existing_data = self._load_existing_data(local_file_path)

        # Add the new response
        existing_data["survey_responses"].append(response_data)

        # Save updated data
        self._save_data(local_file_path, existing_data)
