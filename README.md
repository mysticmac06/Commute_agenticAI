# Transportation Assistant

A Streamlit application that helps users manage their commuting details and verify their driving licenses.

## Features

- Commuting details lookup and management
- License image uploading and OCR processing
- License verification
- Transportation allowance calculation
- Comprehensive report generation

## Setup

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory with the following variables:
   ```
   # API Keys and Sensitive Information
   OPENAI_API_KEY=your_openai_api_key

   # Database connection details
   DB_CONNECTION_STRING=postgresql://username:password@host:port/database

   # Azure Form Recognizer Key and Endpoint
   AZURE_FORM_RECOGNIZER_KEY=your_azure_key
   AZURE_FORM_RECOGNIZER_ENDPOINT=your_azure_endpoint
   ```
4. Run the application:
   ```
   streamlit run streamlit_app.py
   ```

## Usage

1. Upload your driving license through the sidebar
2. Interact with the chatbot to retrieve and manage your commuting details
3. The system will verify your license details
4. Calculate transportation allowance based on your commuting patterns
5. Generate a comprehensive report of your information

## Technologies Used

- Streamlit
- LangChain and LangGraph
- Azure Form Recognizer for OCR
- OpenAI GPT models
- PostgreSQL 