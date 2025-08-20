from dotenv import load_dotenv
import os
from google import genai
from PIL import Image
from io import BytesIO
from google.cloud import storage
from flask import Flask, request, jsonify
from flask_cors import CORS

# Load environment variables
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_CLOUD_PROJECT"] = "storage_api.json"

# Initialize clients
if not google_api_key:
    raise ValueError("GOOGLE_API_KEY environment variable is not set.")
client = genai.Client(api_key=google_api_key)
storage_client = storage.Client()

# Flask app
app = Flask(__name__)
CORS(app)

def get_gemini_vision_response(gcs_uri: str, target_language: str) -> str:
    try:
        path_parts = gcs_uri.replace("gs://", "").split("/")
        bucket_name = path_parts[0]
        blob_name = "/".join(path_parts[1:])

        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        image_data = blob.download_as_bytes()
        img = Image.open(BytesIO(image_data))

        prompt = f"Extract all text from this image and translate it to {target_language}."
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, img]
        )
        return response.text

    except Exception as e:
        return f"Error: {e}"

def upload_image_to_gcs(file, bucket_name, destination_blob_name):
    try:
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(destination_blob_name)
        blob.upload_from_file(file)
        return f"gs://{bucket_name}/{destination_blob_name}"
    except Exception as e:
        return str(e)

# API Routes
@app.route("/process-image", methods=["POST"])
def process_image():
    """
    Upload an image to GCS and process it with Gemini Vision.
    Params (multipart/form-data):
        - file: image file
        - bucket_name: name of GCS bucket
        - target_language: target translation language (default=en)
    """
    try:
        file = request.files["file"]
        bucket_name = request.form["bucket_name"]
        target_language = request.form.get("target_language", "en")

        gcs_uri = upload_image_to_gcs(file, bucket_name, file.filename)
        translated_text = get_gemini_vision_response(gcs_uri, target_language)

        return jsonify({"gcs_uri": gcs_uri, "translated_text": translated_text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
