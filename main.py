from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from typing import List, Optional
from datetime import datetime
import json, os, traceback, base64, openai, io
from openai import AsyncOpenAI
from pydantic import BaseModel
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")
# if not google_api_key:
#     raise Exception("GOOGLE_API_KEY 환경 변수가 없습니다.")
genai.configure(api_key=google_api_key)
gemini_model = genai.GenerativeModel("gemini-2.5-flash")

openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise Exception("OPENAI_API_KEY 환경 변수가 없습니다.")
openai_client = AsyncOpenAI(api_key=openai_api_key)

# MongoDB 연결
mongo_client = AsyncIOMotorClient(os.getenv("MONGODB_URI"))
mongo_db = mongo_client[os.getenv("MONGODB_DATABASE")]
sona_collection = mongo_db[os.getenv("SONA_COLLECTION")]
qhub_collection = mongo_db[os.getenv("QHUB_COLLECTION")]

class ChatRequest(BaseModel):
    prompt: str

@app.post("/api/qhub/sona") #openai-gpt-4o
async def sona(
    message: str = Form(...),
    language: str = Form(...),
    system_instruction: str = Form(...),
    history: str = Form(...),
    files: Optional[List[UploadFile]] = File(None)
):

    print(datetime.utcnow(), "/api/qhub/sona::openai-gpt-4o::start::language:[[", language, "]]")

    chat_history = json.loads(history)
    file_metainfo = []

    def to_openai_role(role):
        role_map = {
            "human": "user",
            "bot": "assistant",
            "assistant": "assistant",
            "user": "user",
            "system": "system"
        }
        return role_map.get(role, "user")

    try:
        openai_messages = []
        # 시스템 프롬프트를 messages 첫번째에 추가
        if system_instruction:
            lang_instruction = system_instruction
            if language == "ko":
              lang_instruction += " Please respond in Korean." #Please respond in English.
            openai_messages.append({"role": "system", "content": lang_instruction})

        # 메시지 히스토리 변환
        for chat in chat_history:
            role = to_openai_role(chat.get("role", "user"))
            #content = chat.get("content", "")
            if "parts" in chat:
                # parts 배열이 오면 text만 합쳐서 content로
                content = " ".join([p.get("text","") for p in chat["parts"]])
            else:
                content = chat.get("content", "")
            openai_messages.append({"role": role, "content": content})

        # 이미지 포함 메시지 포맷 처리(vision)
        content_parts = [{"type": "text", "text": message}]
        if files:
            for f in files:
                content = await f.read()
                file_metainfo.append({
                    "filename": f.filename,
                    "content_type": f.content_type,
                    "size": len(content)
                })
                if f.content_type.startswith("image/"):
                    base64_img = base64.b64encode(content).decode("utf-8")
                    img_datauri = f"data:{f.content_type};base64,{base64_img}"
                    content_parts.append({"type": "image_url", "image_url": {"url": img_datauri}})

        openai_messages.append({"role": "user", "content": content_parts})

        response = await openai_client.chat.completions.create(
            model="gpt-4o", # (멀티모달 지원 최신모델)
            messages=openai_messages,
            max_tokens=1000
        )
        reply_text = response.choices[0].message.content if hasattr(response.choices[0].message, "content") else str(response)

        # MongoDB 저장
        document = {
            "timestamp": datetime.utcnow(),
            "user_message": message,
            "history": chat_history,
            "file_info": file_metainfo,
            "ai_reply": reply_text
        }
        result = await sona_collection.insert_one(document)

        print(datetime.utcnow(), f"mongo_id:[[{result.inserted_id}]] reply:[[{reply_text}]]")

        print(datetime.utcnow(), "/api/qhub/sona::openai-gpt-4o::end::language:[[", language, "]]")

        return JSONResponse({
            "reply": reply_text,
            "mongo_id": str(result.inserted_id)
        })

    except Exception as e:
        print(datetime.utcnow(), traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.post("/api/qhub/qslm") #gemini-2.5-flash
async def qslm(
    runPrompt: str = Form(...),
    language: str = Form(...),
    files: Optional[List[UploadFile]] = File(None)
):

    print(datetime.utcnow(), "/api/qhub/qslm::gemini-2.5-flash::start::language:[[", language, "]]")

    # 파일을 Base64로 변환 + 파일 이름 메타 저장
    file_parts = []
    file_meta = []
    if files:
        for f in files:
            content = await f.read()
            b64_content = base64.b64encode(content).decode()
            file_parts.append({
                "inline_data": {
                    "data": b64_content,
                    "mime_type": f.content_type,
                }
            })
            file_meta.append({"filename": f.filename, "type": f.content_type, "size": len(content)})

    lang_instruction = (
        "Please respond in Korean and ensure the summary is written in a natural, conversational tone."
        if language == "ko" else
        "" #Please respond in English and ensure the summary is written in a natural, conversational tone."
    )

    parts = file_parts + [{
        "text": (
            f'Analyze the provided data based on this request: "{runPrompt}". '
            f"{lang_instruction} Provide a summary, a list of anomalies for 3D visualization, and the raw anomaly data in CSV format."
        )
    }]

    # Gemini API Schema
    response_schema = {
        "type": "object",
        "properties": {
            "summary": { "type": "string", "description": "A natural language summary of the analysis with actionable insights." },
            "anomalies": {
                "type": "array",
                "description": "A list of detected anomalies (x, y, z coordinates and severity) for 3D visualization. Create a realistic but fictional dataset of about 50-100 points simulating defects on a flat surface, where z represents the severity deviation.",
                "items": {
                    "type": "object",
                    "properties": {
                        "x": { "type": "number" },
                        "y": { "type": "number" },
                        "z": { "type": "number" },
                        "severity": { "type": "number" }
                    },
                    "required": ["x", "y", "z", "severity"]
                }
            },
            "csv_data": { "type": "string", "description": "A CSV formatted string containing the raw anomaly data with headers: x,y,z,severity." }
        },
        "required": ["summary", "anomalies", "csv_data"]
    }

    # Gemini 모델 호출
    gemini_response = gemini_model.generate_content(
        [{"role": "user", "parts": parts}],  # 첫 인자는 Content의 리스트
        generation_config={
            "response_mime_type": "application/json",
            "response_schema": response_schema
        }
    )

    # Gemini 응답 파싱
    result = None
    ai_result = None
    try:
        result = gemini_response.text if hasattr(gemini_response, "text") else str(gemini_response)
        ai_result = result if isinstance(result, dict) else eval(result)

        print(datetime.utcnow(), ai_result)

    except Exception as e:
        print(datetime.utcnow(), traceback.format_exc())
        return JSONResponse({"error": "Model response parse error", "detail": str(e)}, status_code=500)

    # --- MongoDB 이력 저장 ---
    document = {
        "timestamp": datetime.utcnow(),
        "runPrompt": runPrompt,
        "language": language,
        "files": file_meta,
        "ai_result": ai_result
    }

    await qhub_collection.insert_one(document)

    print(datetime.utcnow(), "/api/qhub/qslm::gemini-2.5-flash::end::language:[[", language, "]]")

    return JSONResponse(ai_result)
