# Survey Assist API

The following outlines the work to implement a proof of concept of Survey Assist, an API that allows interactions with generative AI utilising the Data Science work to implement a RAG agent used to classify SIC.

## Prerequisites

The code relies on some local environment variables to be set and an appropriately configured sic_soc_llm_config.toml.

The proof of concept has been deployed to GCP, infrastructure as code was not possible in the timelines for the PoC but gcloud commands are available in a section below.

### Running Locally

```bash
export DATA_STORE=local
```

### Running in GCP

```bash
export DATA_STORE=gcp
```

## Implementation

### app.py

This file implements a flask-restx API that is used by the Survey Assist UI to interact with the SIC Classifier and LLM at appropriate points in a user survey journey.  

The code also implements a results endpoint to store outcomes from the survey journey (this may be more appropriate in a separate service) but for expedience was defined as part of this API.

NOTE: The API sets up a vector database to store classification documents that are defined in sic_soc_llm_config.toml - this action should be extracted from the API and made a separate service as it impedes the ability to quickly enhance the API.  The building on the database and calculation of the embeddings takes time and resources meaning when it is deployed as a cloud run service that it takes a resource hungry compute platform and many minutes before the service is ready. It would be better if the vector db / embeddings were a separate service as these will change infrequently whilst the API may be enhanced and deployed more often.

### Example Classify Request

NOTE: api-config-example.yaml describes the API and is used when defining the API in GCP. Example values for host, address, x-google-issuer, x-google-jwks_uri and x-google-audiences would need to be updated based on your GCP API gateway and IAM service account configuration.

Send a POST request to <https://url-of-api/survey-assist/classify>

```json
{
    "llm":"gemini",
    "type": "sic",
    "job_title": "Teach",
    "job_description": "work",
    "org_description": "Education"
}
```

### Example Classify Response

NOTE: For Survey Assist the classified response is never calculated as True.  Initial testing with the latest Gemini model indicated that it was too certain of classification even when there was ambiguity in the classification.

```json
{
    "classified": false,
    "followup": "Could you please provide more information about the specific type of education your company provides, such as the level of education (e.g., primary, secondary, higher education) or the subject area (e.g., science, technology, engineering, mathematics)?",
    "sic_code": "85590",
    "sic_description": "Other education nec",
    "sic_candidates": [
        {
            "sic_code": "85590",
            "sic_descriptive": "Other education nec",
            "likelihood": 0.9
        },
        {
            "sic_code": "85600",
            "sic_descriptive": "Educational support activities",
            "likelihood": 0.8
        },
        {
            "sic_code": "85200",
            "sic_descriptive": "Primary education",
            "likelihood": 0.7
        },
        {
            "sic_code": "85310",
            "sic_descriptive": "General secondary education",
            "likelihood": 0.6
        },
        {
            "sic_code": "85421",
            "sic_descriptive": "First-degree level higher education",
            "likelihood": 0.5
        },
        {
            "sic_code": "85510",
            "sic_descriptive": "Sports and recreation education",
            "likelihood": 0.4
        }
    ],
    "reasoning": "Based on the respondent's job title and description, it is likely that the company is involved in education. However, the specific type of education is not clear. The most likely SIC code is 85590, Other education nec, which covers a wide range of educational activities not elsewhere classified. Other possible SIC codes include 85600, Educational support activities, 85200, Primary education, 85310, General secondary education, 85421, First-degree level higher education, and 85510, Sports and recreation education. To determine the most accurate SIC code, more information is needed about the specific type of education the company provides."
}
```

### Example Survey Response Save Request

The following request is triggered when a survey response is completed and the results of Survey Assist interactions and the survey questions and answers are to be stored.

Survey responses are stored in a GCP bucket

Send a POST request to <https://url-of-api/survey-assist/response>

```json
{
    "user_id": "example.result",
    "survey_responses": [
        {
            "survey_name": "TLFS PoC",
            "responses": [
                {
                    "time_start": "02-12-2024:T01:00:00Z",
                    "time_end": "02-12-2024:T02:00:00Z",
                    "survey_assist_time_start": "02-12-2024:T01:35:00Z",
                    "survey_assist_time_end": "02-12-2024:T01:40:00Z",
                    "survey_schema": {
                        "core_questions": [
                            {
                                "question_id": "q1",
                                "question_name": "paid_job_question",
                                "title": "Paid Job",
                                "question_text": "Did you have a paid job, either as an employee or self-employed, in the week 04 November to 11 November 2024?",
                                "question_description": "",
                                "response_type": "radio",
                                "response_name": "paid-job",
                                "response_options": [
                                  { "id": "paid-job-yes", "label": {"text": "Yes"}, "value": "yes" },
                                  { "id": "paid-job-no", "label": {"text": "No"}, "value": "no" }
                                ],
                                "justification_text": "Placeholder text",
                                "placeholder_field": "",
                                "button_text": "Save and continue",
                                "used_for_classifications": []
                              }
                        ],
                        "survey_assist": {
                            "enabled": true,
                            "question_assist_label": "<br>(Asked by Survey Assist)</br>",
                            "consent": {
                                "required": true,
                                "question_id": "c1",
                                "title": "Survey Assist Consent",
                                "question_name": "survey_assist_consent",
                                "question_text": "Can Survey Assist ask PLACEHOLDER_FOLLOWUP to better understand PLACEHOLDER_REASON?",
                                "justification_text": "<p>Survey Assist generates intelligent follow up questions based on the answers you have given so far to help ONS to better understand your main job or the organisation you work for. ONS asks for your consent as Survey Assist uses artifical intelligence to pose questions that enable us to better understand your survey responses.</p>",
                                "placeholder_reason": "your main job and workplace",
                                "max_followup": 3
                            },
                            "interactions": [
                                {
                                    "after_question_id": "q1",
                                    "type": "classification",
                                    "param": "soc",
                                    "follow_up": {
                                        "allowed": true,
                                        "presentation": {
                                            "immediate": true,
                                            "after_question_id": ""
                                        }
                                    }
                                }
                            ]
                        }
                    },
                    "survey_response": {
                        "questions": 
                        [
                            {
                                "question_id": "q1",
                                "question_text": "Did you have a paid job, either as an employee or self-employed, in the week 04 November to 11 November 2024?",
                                "response": "no",
                                "response_name": "paid-job",
                                "response_options": [
                                    {
                                        "id": "paid-job-yes",
                                        "label": {"text": "Yes"},
                                        "value": "yes"
                                    },
                                    {
                                        "id": "paid-job-no",
                                        "label": {"text": "No"},
                                        "value": "no"
                                    }
                                ],
                                "response_type": "radio"
                            }
                        ]
                    }
                }
            ],
            "survey_assist": {
                "interactions": [
                    {
                        "type": "classification",
                        "response": {
                            "categorisation": {
                                "codeable": false,
                                "codings": [
                                    {
                                        "code": "85310",
                                        "code_description": "General secondary education",
                                        "confidence": 0.7
                                    },
                                    {
                                        "code": "85510",
                                        "code_description": "Sports and recreation education",
                                        "confidence": 0.5
                                    },
                                    {
                                        "code": "85520",
                                        "code_description": "Cultural education",
                                        "confidence": 0.4
                                    }
                                ],
                                "justification": "The respondent's company's main activity is 'education,' the job title is 'teacher,' and the job description mentions teaching in a school, all of which strongly suggest primary education (SIC code 85200). However, other possibilities like secondary education, sports, or cultural education cannot be ruled out without further information.",
                                "sic_code": "85200",
                                "sic_description": "Primary education"
                            },
                            "follow_up": {
                                "questions": [
                                    {
                                        "follow_up_id": "f1.1",
                                        "question_name": "ai_assist_followup",
                                        "question_text": "What age group does the teacher work with? Does the school offer any specialized programs in sports, cultural activities, or secondary education levels?",
                                        "response_type": "text",
                                        "select_options": []
                                    },
                                    {
                                        "follow_up_id": "f1.2",
                                        "question_name": "ai_assist_followup",
                                        "question_text": "Which of these best describes your organisation's activities?",
                                        "response_type": "select",
                                        "select_options": [
                                            "Primary education",
                                            "General secondary education",
                                            "Sports and recreation education",
                                            "Cultural education",
                                            "None of the above"
                                        ]
                                    }
                                ]
                            }
                        },
                        "interaction_sequence": 1
                    },
                    {
                        "type": "classification",
                        "response": {
                            "classified": false,
                            "followup": "Do you teach in a primary school or a secondary school?",
                            "reasoning": "The respondent's company's main activity is education, and the respondent's job title is teacher. The respondent also states that they teach 4-11 year olds only. Based on this information, the most likely SIC code is 85200, which is the code for primary education. However, there is also a possibility that the respondent's company is involved in other education nec (SIC code 85590) or general secondary education (SIC code 85310). A follow-up question is needed to determine the exact SIC code.",
                            "sic_candidates": [
                                {
                                    "likelihood": 0.9,
                                    "sic_code": "85200",
                                    "sic_descriptive": "Primary education"
                                },
                                {
                                    "likelihood": 0.7,
                                    "sic_code": "85590",
                                    "sic_descriptive": "Other education nec"
                                },
                                {
                                    "likelihood": 0.3,
                                    "sic_code": "85310",
                                    "sic_descriptive": "General secondary education"
                                }
                            ],
                            "sic_code": "85200",
                            "sic_description": "Primary education"
                        },
                        "interaction_sequence": 2
                    }
                ]
            }
        }
    ]
}
```

### Example Survey Response Save Response

```json
{
    "user_id": "example.result",
    "survey": "TLFS PoC"
}
```

## Deployment in GCP

The resources to deploy the API were manually added due to time constraints. The API uses the following resources in GCP:

**API Gateway** - This is the entry point for accessing the API and provides authentication via a JWT token. api-config-example.yaml shows the api definition used.

**Cloud Run** - This runs the API code which runs in a container. GCP is able to scale instances based o demand. I deploy the instance and ensure that there is always a single instance running because the embeddings and vector data store take a long time to be created.

### Authentication

Requests to the API require a valid JWT token. In the user interface repository there is a generate_jwt.py application which will generate an appropriate short-lived JWT token.

### Example gcloud commands

**Create API config** example gcloud command:

```bash
gcloud api-gateway api-configs create api-config-v1 \  
    --api=example-api \
    --openapi-spec=api-config.yaml \
    --project=gcp-project-name \
    --backend-auth-service-account=backend-service-user@gcp-project-name.iam.gserviceaccount.com
```

**Update API Gateway config** example gcloud command:

```bash
gcloud api-gateway gateways update example-api-gateway \        
    --api=example-api \
    --api-config=api-config-v1 \
    --location=your-gcp-region \
    --project=gcp-project-name
```

**Deploy the API in Cloud Run** example gcloud command:

```bash
gcloud run deploy example-api \
    --image your-gcp-region-docker.pkg.dev/gcp-project-name/example-api/example-api:latest \
    --region your-gcp-region \
    --platform managed \
    --allow-unauthenticated \
    --port 5000 \
    --memory 8Gi \
    --cpu 4 \
    --min-instances 1 \
    --max-instances 1 \
    --timeout 720
```

NOTE: min-instances and max-instances are set to 1 to prevent the instance being destroyed when there is insufficient traffic (it takes a long time for the service to become ready).
memory and cpu settings need to be specified as the vector db and embeddings is resource intensive
