import os
import threading
import json
from flask import Flask
from flask_restx import Api, Resource, fields
from sic_soc_llm.llm import ClassificationLLM
from sic_soc_llm.embedding import EmbeddingHandler
from sic_soc_llm.save_response import SurveyResponseStore
from sic_soc_llm import setup_logging
from sic_soc_llm.data_models.response_model import SicCandidate

logger = setup_logging("classify_api")

# Retrieve the OpenAI API key from the environment variable
openai_api_key = os.getenv("OPENAI_API_KEY")
data_store = os.getenv("DATA_STORE")  # Local or GCP

if data_store == "gcp":
    bucket_name = os.getenv("BUCKET_NAME")
    logger.info(f"Using GCP bucket: {bucket_name}")
else:
    logger.info("Using local data store")
    bucket_name = None

app = Flask(__name__)
api = Api(app,
          version="1.0",
          title="LLM API",
          description="API for interacting with LLM")

# Namespace for grouping related endpoints
ns = api.namespace("survey-assist", description="Survey Assistance with LLM")

CANDIDATE_LIMIT = 100

#########################
# PoC Classify Models
#########################
interaction_model = api.model(
    "Interaction",
    {
        "input_text": fields.String(required=True,
                                    description="Text input for the LLM"),
        "context": fields.String(required=False,
                                 description="Optional context for the LLM"),
    },
)

classify_model = api.model(
    "Classify",
    {
        "llm": fields.String(required=True,
                             description="LLM Model (gemini or chat-gpt)"),
        "type": fields.String(required=True,
                              description="Type of classification (sic, soc or sic_soc)"),  # noqa: E501
        "job_title": fields.String(required=True,
                                   description="Survey response for Job Title"),
        "job_description": fields.String(required=True,
                                         description="Survey response for Job Description"),  # noqa: E501
        "org_description": fields.String(required=True,
                                         description="Survey response for Organisation / Industry Description"),  # noqa: E501
    },
)

results_model = api.model(
    "Results",
    {
        "user_id": fields.String(required=True,
                                 description="User ID"),
        "survey": fields.String(required=True, description="Survey name"),
        "job_title": fields.String(required=True,
                                   description="Survey response for Job Title"),
        "job_description": fields.String(required=True,
                                         description="Survey response for Job Description"),  # noqa: E501
        "org_description": fields.String(required=True,
                                         description="Survey response for Organisation / Industry Description"),  # noqa: E501
    },
)

sic_candidate_model = api.model(
    "SicCandidate",
    {
        "sic_code": fields.String(required=True,
                                  description="SIC code"),
        "sic_descriptive": fields.String(required=True,
                                         description="SIC code description"),
        "likelihood": fields.Float(required=True, description="Likelihood of match"),
    },
)

classify_response_model = api.model(
    "ClassifyResponse",
    {
        "classified": fields.Boolean(description="Could the input be definitively classified?"),  # noqa: E501
        "followup": fields.String(description="Additional question to help classify"),
        "sic_code": fields.String(description="SIC code"),
        "sic_description": fields.String(description="SIC code description"),
        "sic_candidates": fields.List(
            fields.Nested(sic_candidate_model),
            description="List of potential SIC code candidates"),
        "reasoning": fields.String(description="Reasoning behind the LLM's response"),
    },
)

#########################
# PoC save Results Models
#########################

results_response_model = api.model(
    "ResultsResponse",
    {
        "user_id": fields.String(description="User ID"),
        "survey": fields.String(description="Survey name"),
    },
)

response_model = api.model(
    "Response",
    {
        "response_text": fields.String(description="LLM output text"),
    },
)

#########################
# PoC save Response Models
#########################
# Response Option
response_option_model = api.model("ResponseOption", {
    "id": fields.String(required=True, description="Option ID"),
    "label": fields.Nested(api.model("Label", {
        "text": fields.String(required=True, description="Label text")
    })),
    "value": fields.String(required=True, description="Option value")
})

# Core Question
core_question_model = api.model("CoreQuestion", {
    "question_id": fields.String(required=True, description="Question ID"),
    "question_name": fields.String(required=True, description="Question Name"),
    "title": fields.String(required=True, description="Question Title"),
    "question_text": fields.String(required=True, description="Question Text"),
    "question_description": fields.String(required=False,
                                          description="Question Description"),
    "response_type": fields.String(required=True, description="Response Type"),
    "response_name": fields.String(required=True, description="Response Name"),
    "response_options": fields.List(fields.Nested(response_option_model),
                                    description="List of response options"),
    "justification_text": fields.String(required=False,
                                        description="Justification Text"),
    "placeholder_field": fields.String(required=False, description="Placeholder Field"),
    "button_text": fields.String(required=False, description="Button Text"),
    "used_for_classifications": fields.List(fields.String,
                                            description="List of classifications")
})

# Consent
consent_model = api.model("Consent", {
    "required": fields.Boolean(required=True, description="Is consent required"),
    "question_id": fields.String(required=True, description="Consent Question ID"),
    "title": fields.String(required=True, description="Consent Title"),
    "question_name": fields.String(required=True, description="Consent Question Name"),
    "question_text": fields.String(required=True, description="Consent Question Text"),
    "justification_text": fields.String(required=False,
                                        description="Justification Text"),
    "placeholder_reason": fields.String(required=False,
                                        description="Placeholder Reason"),
    "max_followup": fields.Integer(required=True, description="Maximum Follow-ups")
})

# Survey Assist Interactions
interaction_model = api.model("Interaction", {
    "after_question_id": fields.String(required=True, description="After Question ID"),
    "type": fields.String(required=True, description="Interaction Type"),
    "param": fields.String(required=True, description="Interaction Parameter"),
    "follow_up": fields.Nested(api.model("FollowUp", {
        "allowed": fields.Boolean(required=True, description="Is follow-up allowed"),
        "presentation": fields.Nested(api.model("Presentation", {
            "immediate": fields.Boolean(required=True,
                                        description="Is presentation immediate"),
            "after_question_id": fields.String(required=False,
                                               description="After Question ID")
        }))
    }))
})

# Survey Assist
survey_assist_model = api.model("SurveyAssist", {
    "enabled": fields.Boolean(required=True, description="Is Survey Assist Enabled"),
    "question_assist_label": fields.String(required=False,
                                           description="Question Assist Label"),
    "consent": fields.Nested(consent_model, description="Survey Assist Consent"),
    "interactions": fields.List(fields.Nested(interaction_model),
                                description="List of Survey Assist Interactions")
})

# Survey Schema
survey_schema_model = api.model("SurveySchema", {
    "core_questions": fields.List(fields.Nested(core_question_model),
                                  description="List of Core Questions"),
    "survey_assist": fields.Nested(survey_assist_model,
                                   description="Survey Assist Configuration")
})

# Survey Response
question_response_model = api.model("QuestionResponse", {
    "question_id": fields.String(required=True, description="Question ID"),
    "question_text": fields.String(required=True, description="Question Text"),
    "response": fields.String(required=True, description="User Response"),
    "response_name": fields.String(required=True, description="Response Name"),
    "response_options": fields.List(fields.Nested(response_option_model),
                                    description="List of Response Options"),
    "response_type": fields.String(required=True, description="Response Type")
})

survey_response_model = api.model("SurveyResponse", {
    "questions": fields.List(fields.Nested(question_response_model),
                             description="List of Questions with Responses")
})

# Individual Response
individual_response_model = api.model("IndividualResponse", {
    "time_start": fields.String(required=True, description="Survey Start Time"),
    "time_end": fields.String(required=True, description="Survey End Time"),
    "survey_assist_time_start": fields.String(required=False,
                                              description="Survey Assist Start Time"),
    "survey_assist_time_end": fields.String(required=False,
                                            description="Survey Assist End Time"),
    "survey_schema": fields.Nested(survey_schema_model,
                                   description="Survey Schema"),
    "survey_response": fields.Nested(survey_response_model,
                                     description="Survey Responses")
})

# Survey Responses
survey_responses_model = api.model("SurveyResponses", {
    "survey_name": fields.String(required=True, description="Survey Name"),
    "responses": fields.List(fields.Nested(individual_response_model),
                             description="List of Individual Responses")
})

# Main Model
survey_data_model = api.model("SurveyData", {
    "user_id": fields.String(required=True, description="User ID"),
    "survey_responses": fields.List(fields.Nested(survey_responses_model),
                                    description="List of Survey Responses")
})

# Set up the embeddings, vector db and LLM
embed = EmbeddingHandler()
gemini_llm = ClassificationLLM("gemini-pro", embedding_handler=embed)


def load_embeddings():
    """Load the embeddings in a background thread"""
    embed.embed_index(from_empty=False)


# Start the loading process in a background thread
thread = threading.Thread(target=load_embeddings)
thread.start()

if openai_api_key:
    gpt_chat = ClassificationLLM(
        "gpt-3.5-turbo", openai_api_key=openai_api_key, embedding_handler=embed
    )


def interaction(input_text: str, context: str):
    """Stub function to simulate LLM interaction"""
    # For now, just return a default response text
    return f"Received input: {input_text}. Context: {context}. (LLM response stubbed)"


@ns.route("/ping")
class Ping(Resource):
    def get(self):
        return {"message": "pong"}


@ns.route("/")
class LLMInteraction(Resource):
    @ns.expect(interaction_model)
    @ns.marshal_with(response_model)
    def post(self):
        """Interact with the LLM"""
        data = api.payload  # Parsed input data
        input_text = data.get("input_text")
        context = data.get("context", "")

        # Stubbed LLM interaction
        response_text = interaction(input_text=input_text, context=context)

        return {"response_text": response_text}


# The original classify endpoint that used the pre-existing
# RAG prompt for the LLM.
# TODO - Remove this endpoint once the new classify endpoint is tested
@ns.route("/classify_original")
class LLMClassify(Resource):
    @ns.expect(classify_model)
    @ns.marshal_with(classify_response_model)
    def post(self):
        """Classify the input text using the LLM"""
        data = api.payload  # Parsed input data

        llm = data.get("llm")
        classification_type = data.get("type")
        job_title = data.get("job_title")
        job_description = data.get("job_description")
        industry_descr = data.get("org_description")

        if llm == "gemini":
            if classification_type == "sic":
                response, short_list, prompt = gemini_llm.rag_sic_code(
                    industry_descr, job_title,
                    job_description, candidates_limit=CANDIDATE_LIMIT
                )

            elif classification_type == "soc":
                response = gemini_llm.get_soc_code(
                    job_title, job_description, industry_descr
                )
            elif classification_type == "sic_soc":
                # TODO: Implement this
                response = "SIC_SOC Gemini TODO"
            else:
                response = "Invalid classification type specified"
        elif llm == "chat-gpt" and openai_api_key:
            if classification_type == "sic":
                response, short_list, prompt = gpt_chat.rag_sic_code(
                    industry_descr,
                    job_title,
                    job_description,
                    candidates_limit=CANDIDATE_LIMIT
                )
            elif classification_type == "soc":
                response = gpt_chat.get_soc_code(
                    job_title, job_description, industry_descr
                )
            elif classification_type == "sic_soc":
                response = "SIC_SOC GPT TODO"
            else:
                response = "Invalid classification type specified"

        else:
            response = "Invalid LLM model specified"

        # debug response
        logger.debug(f"Response: {response}")

        # map response to API model
        mapped_response = {
            "classified": response.codable,
            "followup": response.followup or "",
            "sic_code": response.sic_code,
            "sic_description": response.sic_descriptive,
            "sic_candidates": [
                {
                    "sic_code": candidate.sic_code,
                    "sic_descriptive": candidate.sic_descriptive,
                    "likelihood": candidate.likelihood,
                }
                for candidate in response.sic_candidates
            ],
            "reasoning": response.reasoning,
        }

        logger.debug(f"mapped: {str(mapped_response)}")

        return mapped_response


# TODO - move to utility module
def validate_sic_code_in_candidates(response):
    """
    Ensures that the `response.sic_code` and `response.sic_descriptive`
    exist in the `response.sic_candidates`.

    If they do not exist, it inserts the missing entry as the first element.

    :param response: A dictionary containing `sic_code`, `sic_descriptive`,
    and `sic_candidates`.
    :return: The updated response dictionary.
    """
    sic_code = response.sic_code
    sic_descriptive = response.sic_descriptive
    sic_candidates = response.sic_candidates

    if not any(
        candidate.sic_code == sic_code
        and candidate.sic_descriptive == sic_descriptive
            for candidate in sic_candidates):
        # Insert the missing entry at the beginning
        response.sic_candidates.insert(0,
                                       SicCandidate(
                                           sic_code=sic_code,
                                           sic_descriptive=sic_descriptive,
                                           likelihood=0.9))

    return response


# Survey Assist classify endpoint, uses a new prompt for the LLM
# that ranks potentials matches but doesn't aim to definitively classify
@ns.route("/classify")
class LLMSurveyAssist(Resource):
    @ns.expect(classify_model)
    @ns.marshal_with(classify_response_model)
    def post(self):
        """Classify the input text using the LLM"""
        data = api.payload  # Parsed input data

        llm = data.get("llm")
        classification_type = data.get("type")
        job_title = data.get("job_title")
        job_description = data.get("job_description")
        industry_descr = data.get("org_description")

        if llm == "gemini":
            if classification_type == "sic":
                response, short_list, prompt = gemini_llm.sa_rag_sic_code(
                    industry_descr, job_title,
                    job_description, candidates_limit=CANDIDATE_LIMIT
                )

            elif classification_type == "soc":
                response = gemini_llm.get_soc_code(
                    job_title, job_description, industry_descr
                )
            elif classification_type == "sic_soc":
                # TODO: Implement this
                response = "SIC_SOC Gemini TODO"
            else:
                response = "Invalid classification type specified"
        elif llm == "chat-gpt" and openai_api_key:
            if classification_type == "sic":
                response, short_list, prompt = gpt_chat.sa_rag_sic_code(
                    industry_descr,
                    job_title,
                    job_description,
                    candidates_limit=CANDIDATE_LIMIT
                )
            elif classification_type == "soc":
                response = gpt_chat.get_soc_code(
                    job_title, job_description, industry_descr
                )
            elif classification_type == "sic_soc":
                response = "SIC_SOC GPT TODO"
            else:
                response = "Invalid classification type specified"

        else:
            response = "Invalid LLM model specified"

        # debug response
        logger.debug(f"Response: {response}")
        logger.debug(f"Type of response: {type(response)}")

        # Ensure that the `response.sic_code` and `response.sic_descriptive`
        # exist in the `response.sic_candidates`.
        response = validate_sic_code_in_candidates(response)

        # map response to API model
        mapped_response = {
            "classified": False,  # Default to false, prompt chnage for survey assist
            "followup": response.followup or "",
            "sic_code": response.sic_code,
            "sic_description": response.sic_descriptive,
            "sic_candidates": [
                {
                    "sic_code": candidate.sic_code,
                    "sic_descriptive": candidate.sic_descriptive,
                    "likelihood": candidate.likelihood,
                }
                for candidate in response.sic_candidates
            ],
            "reasoning": response.reasoning,
        }

        logger.debug(f"mapped: {str(mapped_response)}")

        return mapped_response


@ns.route("/results")
class LLMSurveyAssistResults(Resource):
    @ns.expect(results_model)
    @ns.marshal_with(results_response_model)
    def post(self):
        data = api.payload  # Parsed input data

        user_id = data.get("user_id")
        survey = data.get("survey")
        job_title = data.get("job_title")
        job_description = data.get("job_description")
        industry_descr = data.get("org_description")

        logger.debug(
            f"Save Result: user_id {user_id}, survey {survey}, "
            f"job title {job_title}, job description {job_description}, "
            f"org description {industry_descr}")

        # map response to API model
        mapped_response = {
            "user_id": user_id,
            "survey": survey,
        }

        logger.debug(f"mapped: {str(mapped_response)}")

        return mapped_response


@ns.route("/response")
class LLMSurveyAssistSaveSurvey(Resource):
    @ns.expect(survey_data_model)
    @ns.marshal_with(results_response_model)
    def post(self):
        data = api.payload  # Parsed input data

        user_id = data.get("user_id")
        survey = data.get("survey_responses")[0].get("survey_name")
        response = data.get("survey_responses")[0].get("responses")[0]
        sa = data.get("survey_responses")[0].get("survey_assist")
        questions = response.get("survey_response").get("questions")

        print("Survey Assist Before: ", sa)

        # Convert response to JSON
        for interaction in sa["interactions"]:
            if isinstance(interaction.get("response"), str):
                interaction["response"] = json.loads(interaction["response"])

        print("Survey Assist After: ", sa)

        combined_data = {
            "response": response,
            "survey_assist": sa
        }
        # for question in response print the question_text and response
        for question in questions:
            logger.debug(f"Question: {question.get('question_text')}, "
                         f"Response: {question.get('response')}")

        # debug response
        logger.debug(f"Save Response: user_id {user_id}, survey {survey}")

        store = SurveyResponseStore(storage_type=data_store,
                                    local_path='./data/store',
                                    gcp_bucket_name=bucket_name)

        store.save_response(survey, user_id, combined_data)

        # map response to API model
        mapped_response = {
            "user_id": user_id,
            "survey": survey,
        }

        logger.debug(f"mapped: {str(mapped_response)}")

        return mapped_response


# Add namespace to the API
api.add_namespace(ns)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)
