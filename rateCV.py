import PyPDF2
from langchain_huggingface import HuggingFaceEndpoint
from langchain.prompts import PromptTemplate
from decouple import AutoConfig

config = AutoConfig()
HF_API_TOKEN = config("HUGGINGFACE_API")


def read_pdf(file_path):
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    return text


def read_jd(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        job_description_text = file.read()
    return job_description_text


cv_text = read_pdf("data\Resume.pdf")  # provide path to your CV
cover_letter = read_pdf("data\Cover_Letter.pdf")  # Cover letter
job_description_text = read_jd("data\jd.txt")  # JD of the job being applied to

template = """<s>[INST]You are an expert HR professional. Your task is to rate the following CV for the role based on the below job description, motivation letter and the parsed CV out of 10 points, where 10 indicates a perfect match and 0 indicates no relevance. Output must be to first give the rating out of 10, then explain the missing skills that can be used to improve the CV. Then at the end keeping it short, explain why you rated like this. 
Job Description: {job_description_text}
Motivation Letter : {cover_letter}
CV: {cv_text}
[INST]"""

prompt_template = PromptTemplate.from_template(template=template)
formatted_prompt_template = prompt_template.format(
    job_description_text=job_description_text,
    cv_text=cv_text,
    cover_letter=cover_letter,
)

repository_id = "mistralai/Mistral-7B-Instruct-v0.3"
# repository_id = "Qwen/QwQ-32B-Preview"
llm = HuggingFaceEndpoint(
    repo_id=repository_id, huggingfacehub_api_token=HF_API_TOKEN, task="text-generation"
)

response = llm.invoke(formatted_prompt_template)
print(response)
