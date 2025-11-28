"""
Transportation Assistant Chatbot

This module implements a transportation assistant chatbot that helps users with their
commuting details and verifies their driving licenses. It combines:

1. LangGraph for conversation flow management
2. LangChain for database interactions
3. Azure Form Recognizer for OCR processing of driving licenses
4. OpenAI's GPT models for natural language understanding

The chatbot follows this workflow:
1. Ask for the user's name
2. Query a database for the user's commuting details
3. Request and verify the user's driving license
4. Process the license using OCR and LLM
5. Connect the license to the transportation profile

Main components:
- SQL Agent: Queries database for commuting information
- OCR Agent: Processes driving license images using Azure OCR and LLM
- Supervisor: Manages the overall conversation flow

Author: [Your Name]
"""

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langchain_openai import ChatOpenAI
from langgraph.func import entrypoint, task
from langgraph.graph import add_messages
import logging
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain.prompts import ChatPromptTemplate
from azure.ai.formrecognizer import DocumentAnalysisClient
from azure.core.credentials import AzureKeyCredential
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
import traceback
import io
import base64
import json
import re
import random
import time
from langchain.schema import AIMessage

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("app1")

# Load environment variables - try to load from .env file
load_dotenv()

# Initialize OpenAI API key with fallback
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    # Fallback to direct key as backup
    openai_api_key = ""
    print("WARNING: No API key found in environment variables.")

model = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_api_key)

# Track response times for LLM calls
def time_llm_call(model, messages, **kwargs):
    """
    Track response time for LLM calls and log the results.
    
    Args:
        model: The language model to invoke
        messages: The messages to send to the model
        **kwargs: Additional arguments to pass to model.invoke
        
    Returns:
        The model response
    """
    global current_llm_timings
    global llm_call_count
    global total_llm_time
    
    start_time = time.time()
    call_id = random.randint(1000, 9999)
    
    # Format a brief preview of the messages for logging
    preview = ""
    if isinstance(messages, list) and len(messages) > 0:
        if isinstance(messages[-1], dict) and "content" in messages[-1]:
            preview = messages[-1]["content"][:50] + "..." if len(messages[-1]["content"]) > 50 else messages[-1]["content"]
        elif hasattr(messages[-1], "content"):
            preview = messages[-1].content[:50] + "..." if len(messages[-1].content) > 50 else messages[-1].content
    
    logger.info(f"LLM CALL #{call_id} STARTED: {preview}")
    
    try:
        response = model.invoke(messages, **kwargs)
        end_time = time.time()
        duration = end_time - start_time
        
        # Get a preview of the response for logging
        response_preview = ""
        if hasattr(response, "content"):
            response_preview = response.content[:50] + "..." if len(response.content) > 50 else response.content
        
        # Log the response time
        logger.info(f"LLM CALL #{call_id} COMPLETED: {duration:.2f} seconds ({duration * 1000:.0f}ms)")
        logger.info(f"LLM RESPONSE #{call_id} PREVIEW: {response_preview}")
        
        # Track call statistics
        llm_call_count += 1
        total_llm_time += duration
        
        # Add to timing history
        timing_entry = {
            "call_id": call_id,
            "duration_seconds": duration,
            "duration_ms": duration * 1000,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "preview": preview,
            "response_preview": response_preview
        }
        
        # Add to global tracking list
        current_llm_timings.append(timing_entry)
        
        # Store timing information in the response if possible
        if hasattr(response, "llm_timing"):
            # Already has timing info
            response.llm_timing["duration_seconds"] = duration
            response.llm_timing["duration_ms"] = duration * 1000
            response.llm_timing["call_id"] = call_id
        else:
            # Add timing info
            try:
                response.llm_timing = timing_entry
            except (AttributeError, TypeError):
                # If we can't add directly to the response, handle gracefully
                pass
        
        return response
    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time
        logger.error(f"LLM CALL #{call_id} ERROR after {duration:.2f}s: {str(e)}")
        raise

# Connection string for the local database
db_connection_string = os.getenv("DB_CONNECTION_STRING")
if not db_connection_string:
    # Fallback connection string
    db_connection_string = "postgresql://postgres:1234@localhost:5432/commuting_app"

# Global variables for document processing
current_img_file = None
latest_ocr_result = None
current_document_type = None
license_selected_fields = []  # Declare global variable at module level
vehicle_selected_fields = []  # For consistency, add for vehicle fields too
insurance_selected_fields = [] # For consistency, add for insurance fields too

# Add new global variables for LLM timing tracking
current_llm_timings = []
llm_call_count = 0
total_llm_time = 0
global_timing_data = []  # New global variable to track all timing data across the conversation

# Function to get the SQL database connection
def get_sql_db():
    logger.info("Connecting to database")
    # Use the connection string to create the database connection
    return SQLDatabase.from_uri(db_connection_string)

# Function to create SQL agent with database access
def create_agent():
    logger.info("Creating SQL agent")
    
    # Get the database connection
    db = get_sql_db()
    
    # Initialize the LLM
    llm = ChatOpenAI(temperature=0, model="gpt-4o-mini", openai_api_key=openai_api_key)
    
    # Create the toolkit with both db and LLM parameters
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    
    # Create the SQL agent with the toolkit
    agent_executor = create_sql_agent(
        llm=llm,
        toolkit=toolkit,
        verbose=True,
        agent_type="openai-functions",
    )
    
    return agent_executor

# Azure OCR functions
def extract_text_from_image(img_file):
    """Extract text from an uploaded image using Azure OCR"""
    # Check if image file is valid
    if not img_file:
        logger.error("No image file provided for OCR processing")
        raise ValueError("No image file was provided")
    
    try:
        # Log that we're starting the extraction
        logger.info(f"Extracting text from uploaded image")
        
        # Log the image file size and type
        img_size = len(img_file.getvalue()) if hasattr(img_file, 'getvalue') else 'unknown'
        img_name = getattr(img_file, 'name', 'unnamed')
        logger.info(f"Image file: {img_name}, size: {img_size} bytes")
        
        # Get the Azure endpoint and key from environment variables
        endpoint = os.environ.get("AZURE_FORM_RECOGNIZER_ENDPOINT")
        key = os.environ.get("AZURE_FORM_RECOGNIZER_KEY")

        logger.info(f"Using Azure endpoint: {endpoint[:30]}...")
        
        # Create an Azure Form Recognizer client
        document_analysis_client = DocumentAnalysisClient(
            endpoint=endpoint, 
            credential=AzureKeyCredential(key)
        )
        
        try:
            # Analyze the document with Azure OCR
            poller = document_analysis_client.begin_analyze_document("prebuilt-read", img_file)
            result = poller.result()
            
            # Extract text from the document
            extracted_text = ""
            for page in result.pages:
                for line in page.lines:
                    extracted_text += line.content + "\n"
            
            if not extracted_text.strip():
                logger.warning(f"Azure OCR returned empty text for image {img_name}")
                return "No text could be extracted from this image."
                
            logger.info(f"Successfully extracted {len(extracted_text)} characters of text")
            return extracted_text
        except Exception as azure_error:
            # Log Azure specific errors
            logger.error(f"Error extracting text from image: {azure_error}", exc_info=True)
            
            # Check for specific Azure errors that indicate format issues
            error_str = str(azure_error)
            error_message = ""
            
            if "InvalidContent" in error_str:
                error_message = "The image format is not supported by Azure OCR. Please try converting to JPEG format."
            elif "format is unsupported" in error_str:
                error_message = "This image format is unsupported. Try using JPG, PNG, PDF, or TIFF formats."
            elif "decode" in error_str.lower() or "corrupt" in error_str.lower():
                error_message = "The image appears to be corrupted. Please try uploading a different copy."
            elif "size limit" in error_str.lower() or "too large" in error_str.lower():
                error_message = "The image is too large for processing. Please resize it to under 10MB."
            else:
                error_message = f"Azure OCR error: {azure_error}"
            
            logger.warning(f"Azure OCR error for image {img_name}: {error_message}")
            
            # Note that we're raising a specific error so the calling functions can handle it appropriately
            raise ValueError(f"OCR PROCESSING ERROR: {error_message}")
            
    except Exception as e:
        # Handle general errors
        logger.error(f"Error in extract_text_from_image: {e}", exc_info=True)
        
        # If this is our specific OCR error from above, just pass it through
        if isinstance(e, ValueError) and "OCR PROCESSING ERROR" in str(e):
            raise
        
        # Otherwise wrap in a more generic error
        raise ValueError(f"Failed to extract text from image: {e}")

def process_ocr(query, username, img_file=None):
    """Process OCR to extract license details using Azure Form Recognizer and LLM"""
    logger.info(f"Processing OCR for user: {username}")
    
    # Initialize LLM for processing with API key
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)
    
    if img_file:
        # Step 1: Extract raw text from image using Azure Form Recognizer
        extracted_text = extract_text_from_image(img_file)
        logger.info(f"Raw extracted text from image: {extracted_text[:200]}...")
        
        if extracted_text.startswith("Error") or extracted_text == "No image file provided":
            return extracted_text
        
        # Step 2: Check for selected fields from the global context
        # This will be set by the streamlit app when a user configures their settings
        selected_fields = []
        document_type = current_document_type
        
        # Import any global variables from the streamlit app that might be available
        try:
            import streamlit as st
            if document_type == "driver_license" and hasattr(st.session_state, "license_fields"):
                selected_fields = st.session_state.license_fields
            elif document_type == "vehicle_inspection" and hasattr(st.session_state, "vehicle_fields"):
                selected_fields = st.session_state.vehicle_fields
            elif document_type == "insurance" and hasattr(st.session_state, "insurance_fields"):
                selected_fields = st.session_state.insurance_fields
        except ImportError:
            # Fallback if streamlit isn't available
            logger.warning("Could not import streamlit to get field selections")
            # Default fields for each document type
            if document_type == "driver_license":
                selected_fields = ["Full Name", "License Number", "Expiry Date"]
            elif document_type == "vehicle_inspection":
                selected_fields = ["License Plate Number", "Owner's Name", "Vehicle Model", "Vehicle Inspection Expiration Date"]
            elif document_type == "insurance":
                selected_fields = ["Insurance Company Name", "Insurance Certificate Number", "Insurance Period"]
        
        logger.info(f"Selected fields for {document_type}: {selected_fields}")
        
        # Step 3: Use LLM to interpret and structure the extracted text based on selected fields
        if document_type == "driver_license":
            # Create a field request string for the prompt
            field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
            
            ocr_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are an OCR processing assistant specialized in extracting information from driving licenses.
                
                Extract ONLY the following specific details from the provided text:
                {field_request}
                
                Format your response as a structured output with ONLY the requested fields:
                ```
                {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
                ```
                
                Include only these extracted details in your response, nothing else.
                """),
                ("human", f"Here's the extracted text from a driving license:\n\n{extracted_text}"),
            ])
        elif document_type == "vehicle_inspection":
            # Create a field request string for the prompt
            field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
            
            ocr_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are an OCR processing assistant specialized in extracting information from vehicle inspection certificates.
                
                Extract ONLY the following specific details from the provided text:
                {field_request}
                
                Format your response as a structured output with ONLY the requested fields:
                ```
                {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
                ```
                
                Include only these extracted details in your response, nothing else.
            """),
                ("human", f"Here's the extracted text from a vehicle inspection certificate:\n\n{extracted_text}"),
            ])
        elif document_type == "insurance":
            # Create a field request string for the prompt
            field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
            
            ocr_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are an OCR processing assistant specialized in extracting information from automobile liability insurance certificates.
                
                Extract ONLY the following specific details from the provided text:
                {field_request}
                
                Format your response as a structured output with ONLY the requested fields:
                ```
                {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
                ```
                
                Include only these extracted details in your response, nothing else.
                """),
                ("human", f"Here's the extracted text from an automobile insurance certificate:\n\n{extracted_text}"),
            ])
        else:
            # Generic OCR prompt if we can't determine the document type
            ocr_prompt = ChatPromptTemplate.from_messages([
                ("system", """You are an OCR processing assistant for documents.
                
                Extract any relevant information from the provided text and format it in a clean structure.
                """),
                ("human", f"Here's the extracted text from a document:\n\n{extracted_text}"),
            ])
        
        # Process with LLM to get structured data
        response = llm.invoke(ocr_prompt.format(query=query))
        logger.info(f"LLM processed OCR result: {response.content}")
        return response.content
        
    else:
        # If no image provided, instruct the user to upload one
        ocr_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an OCR processing assistant for documents.
            
            The user is asking about uploading their document. Instruct them to upload their document image
            using the upload button so you can extract the details.
            """),
            ("human", "{query}"),
        ])
        
        # Use LLM to generate a helpful response
        response = llm.invoke(ocr_prompt.format(query=query))
        return response.content

# Functional API - SQL Agent
@task
def execute_sql_query(messages):
    """Execute SQL query to get commuting details based on user's name"""
    # Extract name from the conversation
    all_content = []
    for m in messages:
        # Handle both dict messages and LangChain message objects
        if isinstance(m, dict) and isinstance(m.get("content", ""), str):
            all_content.append(m["content"])
        elif hasattr(m, "content") and isinstance(m.content, str):
            all_content.append(m.content)
    
    all_content = " ".join(all_content)
    
    # Use LLM to extract name from conversation
    name_extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a name extraction assistant. Extract the user's name from their message.
        The name might be mentioned in formats like:
        - "My name is John"
        - "I am John"
        - "This is John"
        - "John here"
         -if there is only one word, return that word as the name
        - Or simply mentioned in conversation
        
        Return ONLY the name, nothing else. 
        Make sure to return the name exactly as it appears in the message, preserving case.
        """),
        ("human", "Extract the name from this conversation:\n{text}")
    ])
    
    # Use a separate LLM instance for name extraction
    name_extractor = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=openai_api_key
    )
    
    # Format the prompt and get the name
    formatted_prompt = name_extraction_prompt.format_messages(text=all_content)
    response = name_extractor.invoke(formatted_prompt)
    logger.info(f"LLM extracted username: {response.content.strip()}")
    username = response.content.strip()
    
    if not username or username.lower() == "unknown":
        username = "unknown"
    
    logger.info(f"LLM extracted username: {username}")
    
    try:
        # Create the agent
        agent = create_agent()
        
        # Create the natural language query for commuting details
        natural_language_query = (
            f"Get the commuting details for user {username}. "
            "Format the output as follows:\n"
            "• User: [username]\n"
            "• Mode of Transport: [mode]\n"
            "• Address: [address]\n"
            "• Distance: [distance] km\n"
            "Make sure to include all available details and format them exactly as shown above."
        )
        
        # Add context about the user to the query
        contextualized_query = f"For user '{username}': {natural_language_query}"
        logger.info(f"Contextualized query: {contextualized_query}")
        
        # Use the agent to process the query
        result = agent.invoke({"input": contextualized_query})
        logger.info(f"SQL agent result: {result}")
        
        # Extract the output from the result
        if isinstance(result, dict) and "output" in result:
            query_result = result["output"]
        else:
            query_result = str(result)
            
        # If no results found, provide a clear message
        if "no results" in query_result.lower() or "not found" in query_result.lower():
            query_result = f"I couldn't find any commuting details for {username} in our database. Would you like to provide your commuting details?"
    except Exception as e:
        logger.error(f"Error executing SQL agent query: {e}", exc_info=True)
        query_result = f"I encountered an error while querying the database: {str(e)}"
    
    # Check if the query result already has the formatting we want
    if query_result.startswith("Here are") and "• User:" in query_result:
        # The result is already formatted, use it directly
        formatted_result = query_result
    else:
        # The result needs formatting
        formatted_result = query_result
    
    system_message = {
        "role": "system", 
        "content": (
            "You are a helpful transportation assistant. Present the commuting details in a friendly way. "
            "If commuting details are found, show them response and then ask if the user would like to upload any documents "
            "like their driving license, vehicle inspection certificate, or automobile insurance. "
            "If no commuting details are found, ask the user if they would like to provide their commuting information. "
            "Do NOT repeat the commuting details in your response - they are already properly formatted."
        )
    }
    
    # Create a function message with required name field
    function_message = {
        "role": "function", 
        "name": "database_query",
        "content": formatted_result
    }

    response = model.invoke(
        [system_message] + messages + [function_message]
    )
    return response

@entrypoint()
def sql_agent(state):
    # Start timing
    start_time = time.time()
    agent_name = "sql_agent"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        sql_response = execute_sql_query(state['messages']).result()
        messages = add_messages(state['messages'], [sql_response])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return with timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
    except Exception as e:
        # Log error with timing
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}")
        
        # Create error message
        error_message = {
            "role": "assistant",
            "content": f"I'm sorry, I encountered an error retrieving your commuting information: {str(e)}"
        }
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Include timing info for errors too
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages}
        result["timing"] = timing_info
        return result

sql_agent.name = "sql_agent"

def extract_name_from_conversation(messages):
    """Extract name from conversation using LLM"""
    all_content = []
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("content", ""), str):
            all_content.append(m["content"])
        elif hasattr(m, "content") and isinstance(m.content, str):
            all_content.append(m.content)
    
    all_content = " ".join(all_content)
    
    name_extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a name extraction assistant. Extract the user's name from their message.
        The name might be mentioned in formats like:
        - "My name is John"
        - "I am John"
        - "This is John"
        - "John here"
        - Or simply mentioned in conversation
        
        Return ONLY the name, nothing else. If no name is found, return "unknown".
        Make sure to return the name exactly as it appears in the message, preserving case.
        """),
        ("human", "Extract the name from this conversation:\n{text}")
    ])
    
    name_extractor = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=openai_api_key
    )
    
    try:
        formatted_prompt = name_extraction_prompt.format_messages(text=all_content)
        response = time_llm_call(name_extractor, formatted_prompt)
        username = response.content.strip()
        
        logger.info(f"Extracted username from conversation: {username}")
        return username
    except Exception as e:
        logger.error(f"Error extracting username: {e}", exc_info=True)
        return "User"

# Rename existing ocr_agent to ocr_driver_license and maintain the same functionality
@task
def process_driver_license_image(messages):
    """Process driver's license image with OCR and extract details"""
    global current_img_file
    global latest_ocr_result
    global current_document_type
    global license_selected_fields
    
    # Extract username using the LLM function
    username = extract_name_from_conversation(messages)
    logger.info(f"Extracted username for driver license OCR processing: {username}")
    
    # Get the image file from the global variable
    img_file = current_img_file
    logger.info(f"Processing driver license - Image file received: {img_file is not None}")
    
    # Set the current document type
    current_document_type = "driver_license"
    
    # IMPROVED LOGGING: Log what fields we're looking for and how we're getting them
    logger.info("============ DRIVER LICENSE FIELD SELECTION START ============")
    
    # Get selected fields from global variable first, then try Streamlit session state
    selected_fields = license_selected_fields if license_selected_fields else []
    logger.info(f"Initial selected fields from global variable: {selected_fields}")
    
    # If not available in global variable, try to get from Streamlit session state
    if not selected_fields:
        try:
            import streamlit as st
            
            # Log all the keys in session state to help debug
            logger.info(f"All session state keys: {list(st.session_state.keys())}")
            
            # Check if license_fields exists directly in session state dictionary
            if "license_fields" in st.session_state:
                logger.info(f"Found license_fields in session state as dictionary key")
                selected_fields = list(st.session_state["license_fields"])
                logger.info(f"Fields retrieved from session state dictionary: {selected_fields}")
                
                # Update global variable for future use
                license_selected_fields = selected_fields
                logger.info(f"Updated global variable with session state fields: {license_selected_fields}")
                
        except Exception as e:
            logger.error(f"Error accessing streamlit session state: {str(e)}", exc_info=True)
            logger.warning("Could not import streamlit or access session state properly")
    
    # If still no selected fields, use defaults
    if not selected_fields:
        selected_fields = ["Full Name", "License Number", "Expiry Date"]
        logger.warning(f"No license fields were found, using default fields: {selected_fields}")
        
        # Save to global variable for consistency
        license_selected_fields = selected_fields
    
    # Log the final list of fields that will be used
    logger.info(f"FINAL LICENSE FIELDS BEING USED (BEFORE PROCESSING): {selected_fields}")
    logger.info("============ DRIVER LICENSE FIELD SELECTION END ============")
    
    # 1. Process the license using Azure OCR and LLM
    query = "Process my driving license"
    if img_file:
        logger.info(f"Processing driver license image for user: {username}, file: {getattr(img_file, 'name', 'unnamed')}")
        
        # Extract text from image
        extracted_text = extract_text_from_image(img_file)
        
        # Create field request string for the prompt
        field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
        
        # Use LLM to process the extracted text with license specific prompting
        license_prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are an OCR processing assistant specialized in extracting information from driver licenses.
            
            Extract ONLY the following specific details from the provided text:
            {field_request}
            
            Format your response as a structured output with ONLY the requested fields:
            ```
            {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
            ```
            
            Include ONLY these extracted details in your response, nothing else.
            Do NOT include any fields that were not specifically requested.
            """),
            ("human", f"Here's the extracted text from a driver license:\n\n{extracted_text}"),
        ])
        
        # Process with LLM to get structured data
        response = time_llm_call(model, license_prompt.format(query=query))
        raw_ocr_result = response.content
        logger.info(f"Raw driver license OCR result (before filtering): {raw_ocr_result}")
        
        # Force strict filtering to guarantee only selected fields are included
        filtered_result = ""
        try:
            import re
            logger.info(f"STRICT FILTERING - Using these fields: {selected_fields}")
            # Process each selected field
            for field in selected_fields:
                pattern = fr"{re.escape(field)}:\s*([^\n]+)"
                match = re.search(pattern, raw_ocr_result)
                if match:
                    value = match.group(1).strip()
                    filtered_result += f"{field}: {value}\n"
                else:
                    filtered_result += f"{field}: Not found\n"
            
            ocr_result = filtered_result
            logger.info(f"Strictly filtered driver license OCR result: {ocr_result}")
        except Exception as e:
            logger.error(f"Error filtering license OCR result: {e}", exc_info=True)
            # Create a fallback with selected fields
            ocr_result = "\n".join([f"{field}: Not found" for field in selected_fields])
            logger.warning(f"Using fallback license OCR result due to filtering error: {ocr_result}")
        
        # Final log of exactly what fields are being used
        logger.info(f"FINAL license fields being used: {selected_fields}")
        
        # Make sure we record the actual fields we used for verification
        if license_selected_fields != selected_fields:
            license_selected_fields = selected_fields
            logger.info(f"UPDATED GLOBAL LICENSE FIELDS: {license_selected_fields}")
            
    else:
        # Check if the user mentioned uploading a license
        all_content = " ".join([m.content if hasattr(m, "content") else m.get("content", "") for m in messages if isinstance(m, dict) or hasattr(m, "content")])
        if "upload" in all_content.lower() or "license" in all_content.lower():
            logger.info("User mentioned license but no image was provided")
            ocr_result = "Please upload your driving license using the upload button above."
        else:
            # For demonstration purposes, simulate license details
            logger.info(f"Simulating license details for demo with fields: {selected_fields}")
            
            # Create the simulated data with only the selected fields
            all_demo_fields = {
                "Full Name": "KULAL BHUVITH GANGADHAR",
                "License Number": "DL12345678",
                "Issue Date": "2020-03-10",
                "Expiry Date": "2025-03-10",
                "Address": "123 Main Street, Anytown, ST 12345"
            }
            
            # Filter to include only selected fields
            demo_data = ""
            for field in selected_fields:
                if field in all_demo_fields:
                    demo_data += f"{field}: {all_demo_fields[field]}\n"
                else:
                    demo_data += f"{field}: Not available\n"
            
            ocr_result = demo_data
            logger.info(f"Simulated license OCR result (selected fields only): {ocr_result}")
    
    # Store the raw OCR result directly without any processing
    # Use a global variable to pass OCR result directly to verification agent
    latest_ocr_result = ocr_result
    logger.info(f"Stored driver license OCR result in global variable for verification agent: {ocr_result[:100]}...")
    
    # 2. Create the response
    system_message = {
        "role": "system", 
        "content": (
            "You are a transportation assistant processing driving license information. "
            "Thank the user for providing their license. Show the license details you extracted "
            "and let them know the license will be verified. Be friendly and professional. "
            "VERY IMPORTANT: Only show the fields that were actually extracted, and NEVER mention or refer to "
            "any fields that weren't explicitly extracted. The user has specifically selected only certain "
            "fields to extract, so don't mention any other possible fields."
        )
    }
    
    # Create a function message with the OCR result
    function_message = {
        "role": "function", 
        "name": "license_verification",
        "content": f"Extracted license details:\n{ocr_result}"
    }
    
    # 3. Generate the response using the model
    response = time_llm_call(
        model,
        [system_message, function_message]
    )
    return response

@entrypoint()
def ocr_driver_license(state):
    """Process driving license with OCR and extract details"""
    # Start timing
    start_time = time.time()
    agent_name = "ocr_driver_license"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Get the messages for processing
        messages = state.get("messages", [])
        
        # Process the license image
        license_response = process_driver_license_image(messages).result()
        
        # Ensure the response is in a dictionary format (not a LangChain message object)
        if hasattr(license_response, "content"):
            ocr_message = {"role": "assistant", "content": license_response.content}
        elif isinstance(license_response, dict) and "content" in license_response:
            ocr_message = license_response
        else:
            ocr_message = {"role": "assistant", "content": str(license_response)}
        
        # Add to conversation
        messages = add_messages(messages, [ocr_message])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return with timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
    except Exception as e:
        # Log the error
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}", exc_info=True)
        
        # Create an error message for the user
        error_message = {
            "role": "assistant",
            "content": f"I'm sorry, I encountered an error processing your driving license: {str(e)}"
        }
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Include timing info for errors too
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages}
        result["timing"] = timing_info
        return result

ocr_driver_license.name = "ocr_driver_license"

# Add new Vehicle Inspection Certificate agent
@task
def process_vehicle_inspection_image(messages):
    """Process vehicle inspection certificate with OCR and extract details"""
    global current_img_file
    global latest_ocr_result
    global current_document_type
    global vehicle_selected_fields
    
    # Extract username using the LLM function
    username = extract_name_from_conversation(messages)
    logger.info(f"Extracted username for vehicle inspection OCR processing: {username}")
    
    # Get the image file from the global variable
    img_file = current_img_file
    logger.info(f"Processing vehicle inspection - Image file received: {img_file is not None}")
    
    # Set the current document type
    current_document_type = "vehicle_inspection"
    
    # IMPROVED LOGGING: Log what fields we're looking for and how we're getting them
    logger.info("============ VEHICLE INSPECTION FIELD SELECTION START ============")
    
    # Get selected fields from global variable first, then try Streamlit session state
    selected_fields = vehicle_selected_fields if vehicle_selected_fields else []
    logger.info(f"Initial selected fields from global variable: {selected_fields}")
    
    if not selected_fields:
        try:
            import streamlit as st
            
            # Log all the keys in session state to help debug
            logger.info(f"All session state keys: {list(st.session_state.keys())}")
            
            # Try with dictionary access first (recommended)
            if "vehicle_fields" in st.session_state and st.session_state["vehicle_fields"]:
                selected_fields = list(st.session_state["vehicle_fields"])
                logger.info(f"Retrieved vehicle fields from session state dict: {selected_fields}")
                # Update global for future use
                vehicle_selected_fields = selected_fields
            # Fallback to attribute access if needed
            elif hasattr(st.session_state, "vehicle_fields") and st.session_state.vehicle_fields:
                selected_fields = list(st.session_state.vehicle_fields)
                logger.info(f"Retrieved vehicle fields from session state attr: {selected_fields}")
                # Update global for future use
                vehicle_selected_fields = selected_fields
        except Exception as e:
            logger.error(f"Error accessing streamlit session state: {str(e)}", exc_info=True)
            logger.warning("Could not import streamlit or access session state properly")
    
    # If still no selected fields, use defaults
    if not selected_fields:
        selected_fields = ["License Plate Number", "Owner's Name", "Vehicle Model", "Vehicle Inspection Expiration Date"]
        vehicle_selected_fields = selected_fields
        logger.warning(f"No vehicle fields were found, using default fields: {selected_fields}")
    
    # Log the final fields being used
    logger.info(f"FINAL vehicle fields being used: {selected_fields}")
    logger.info("============ VEHICLE INSPECTION FIELD SELECTION END ============")
    
    # 1. Process the vehicle inspection using Azure OCR and LLM
    query = "Process my vehicle inspection certificate"
    if img_file:
        logger.info(f"Processing vehicle inspection image for user: {username}, file: {getattr(img_file, 'name', 'unnamed')}")
        
        try:
            # Extract text from image
            extracted_text = extract_text_from_image(img_file)
            logger.info(f"Successfully extracted text from vehicle inspection image")
            
            # Create field request string for the prompt
            field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
            
            # Use proper message format instead of ChatPromptTemplate to avoid errors
            system_prompt = f"""You are an OCR processing assistant specialized in extracting information from vehicle inspection certificates.
            
            Extract ONLY the following specific details from the provided text:
            {field_request}
            
            Format your response as a structured output with ONLY the requested fields:
            ```
            {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
            ```
            
            Include ONLY these extracted details in your response, nothing else.
            Do NOT include any fields that were not specifically requested.
            """
            
            # Use direct message format instead of ChatPromptTemplate
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Here's the extracted text from a vehicle inspection certificate:\n\n{extracted_text}"}
            ]
            
            # Process with LLM to get structured data
            response = time_llm_call(model, messages)
            raw_ocr_result = response.content
            logger.info(f"Raw vehicle inspection OCR result (before filtering): {raw_ocr_result}")
            
            # Force strict filtering to guarantee only selected fields are included
            filtered_result = ""
            try:
                import re
                logger.info(f"STRICT FILTERING - Using these fields: {selected_fields}")
                # Process each selected field
                for field in selected_fields:
                    pattern = fr"{re.escape(field)}:\s*([^\n]+)"
                    match = re.search(pattern, raw_ocr_result)
                    if match:
                        value = match.group(1).strip()
                        filtered_result += f"{field}: {value}\n"
                    else:
                        filtered_result += f"{field}: Not found\n"
                
                ocr_result = filtered_result
                logger.info(f"Strictly filtered vehicle inspection OCR result: {ocr_result}")
            except Exception as e:
                logger.error(f"Error filtering vehicle inspection OCR result: {e}", exc_info=True)
                # Create a fallback with selected fields
                ocr_result = "\n".join([f"{field}: Not found" for field in selected_fields])
                logger.warning(f"Using fallback vehicle inspection OCR result due to filtering error: {ocr_result}")
            
            # Make sure we record the actual fields we used for verification
            if vehicle_selected_fields != selected_fields:
                vehicle_selected_fields = selected_fields
                logger.info(f"UPDATED GLOBAL VEHICLE FIELDS: {vehicle_selected_fields}")
                
        except Exception as ocr_error:
            # Handle OCR errors gracefully
            logger.error(f"Error in vehicle inspection OCR processing: {str(ocr_error)}", exc_info=True)
            
            # For demonstration purposes, provide simulated data when OCR fails
            logger.info(f"OCR failed, simulating vehicle inspection details with fields: {selected_fields}")
            
            # Create the simulated data with only the selected fields
            all_demo_fields = {
                "License Plate Number": "ABC-123",
                "Owner's Name": username.upper() if username != "unknown" else "SAMPLE OWNER",
                "Vehicle Model": "Toyota Corolla",
                "Year of Manufacture": "2018",
                "Vehicle Inspection Expiration Date": "2025-06-30"
            }
            
            # Filter to include only selected fields
            ocr_result = ""
            for field in selected_fields:
                if field in all_demo_fields:
                    ocr_result += f"{field}: {all_demo_fields[field]}\n"
                else:
                    ocr_result += f"{field}: Not available in demo\n"
            
            logger.info(f"Simulated vehicle inspection data (OCR error fallback): {ocr_result}")
    else:
        # No image file was provided
        logger.info(f"No vehicle inspection image provided, using placeholder text")
        ocr_result = "Please upload your vehicle inspection certificate using the upload button above."
    
    # Store the raw OCR result in global variable for verification agent
    latest_ocr_result = ocr_result
    logger.info(f"Stored vehicle inspection OCR result in global variable: {ocr_result[:100]}...")
    
    # 2. Create the response
    system_message = {
        "role": "system", 
        "content": (
            "You are a transportation assistant processing vehicle inspection certificate information. "
            "Thank the user for providing their vehicle inspection certificate. Show the details you extracted "
            "and let them know the certificate will be verified. Be friendly and professional. "
            f"CRITICALLY IMPORTANT: You MUST ONLY show the following {len(selected_fields)} fields that the user selected: {', '.join(selected_fields)}. "
            "DO NOT show ANY other fields under any circumstances, even if they were extracted. "
            "Format each selected field with a bold field name followed by the value, e.g. **Field Name:** Value. "
            "If the OCR process failed, mention that you're showing example data while we work to improve our document scanning."
        )
    }
    
    # Create a function message with the OCR result
    function_message = {
        "role": "function", 
        "name": "vehicle_inspection_verification",
        "content": f"Extracted vehicle inspection details:\n{ocr_result}"
    }
    
    # 3. Generate the response using the model
    response = time_llm_call(
        model,
        [system_message, function_message]
    )
    
    return response

@entrypoint()
def ocr_vehicle_inspection(state):
    """Process vehicle inspection certificate with OCR and extract details"""
    # Start timing
    start_time = time.time()
    agent_name = "ocr_vehicle_inspection"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Declare global variables
        global current_img_file
        global latest_ocr_result
        global current_document_type
        
        # Get the model 
        model = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            openai_api_key=openai_api_key
        )
        
        # Get messages for context
        messages = state.get("messages", [])
        
        # Log start of main processing
        logger.info(f"{agent_name}: Starting image processing with global image: {current_img_file is not None}")
        
        try:
            # Process the image and get OCR results
            result = process_vehicle_inspection_image(messages)
            
            # Ensure response is a dictionary
            if hasattr(result, "result"):
                result = result.result()
                
            if hasattr(result, "content"):
                ocr_response = result.content
            elif isinstance(result, dict) and "content" in result:
                ocr_response = result["content"]
            else:
                ocr_response = str(result)
                
            logger.info(f"{agent_name}: Processing completed, response length: {len(ocr_response) if ocr_response else 0}")
            
            # Create an assistant message with the OCR result
            ocr_message = {
                "role": "assistant", 
                "content": ocr_response
            }
            
            # Add OCR result to messages, ensuring it's displayed to the user
            messages = add_messages(messages, [ocr_message])
            
            # Log for debugging - confirm we're adding the OCR message to the output
            if ocr_message and ocr_message.get("content"):
                logger.info(f"{agent_name}: Added OCR result to output: {ocr_message['content'][:100]}...")
            else:
                logger.warning(f"{agent_name}: OCR result message was empty or None")
        except Exception as ocr_error:
            logger.error(f"Error processing vehicle inspection image: {str(ocr_error)}", exc_info=True)
            error_message = {
                "role": "assistant",
                "content": f"I'm sorry, I encountered an error processing your vehicle inspection certificate: {str(ocr_error)}"
            }
            messages = add_messages(messages, [error_message])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return with timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
    except Exception as e:
        # Log error with timing
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}")
        
        # Create error message
        error_message = {
            "role": "assistant",
            "content": f"I'm sorry, I encountered an error: {str(e)}"
        }
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Include timing info for errors too
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages}
        result["timing"] = timing_info
        return result

ocr_vehicle_inspection.name = "ocr_vehicle_inspection"

@task
def process_insurance_image(image, model, llm_type="openai", selected_fields=None):
    """Process an insurance image and extract details using OCR."""
    global current_img_file
    global latest_ocr_result
    global current_document_type
    global insurance_selected_fields
    
    # Set the document type
    current_document_type = "insurance"
    
    # Get username using the name extraction function
    try:
        username = extract_name_from_conversation([])
    except:
        username = "unknown"
    logger.info(f"[{username}] Processing insurance image")
    
    # FIELD SELECTION: Use explicit passed fields first, then global, then try session state
    
    # 1. Check if fields were directly passed as parameter
    if selected_fields and isinstance(selected_fields, list) and len(selected_fields) > 0:
        logger.info(f"[{username}] Using directly passed insurance fields: {selected_fields}")
    
    # 2. Try using the global variable if no direct parameters
    elif insurance_selected_fields:
        selected_fields = list(insurance_selected_fields)
        logger.info(f"[{username}] Using insurance fields from global variable: {selected_fields}")
    
    # 3. If still no fields, try session state
    else:
        try:
            import streamlit as st
            logger.info(f"[{username}] SESSION STATE KEYS: {list(st.session_state.keys())}")
            
            # Try dictionary access first (recommended approach)
            if "insurance_fields" in st.session_state and st.session_state["insurance_fields"]:
                selected_fields = list(st.session_state["insurance_fields"])
                logger.info(f"[{username}] Retrieved insurance fields from session state dictionary: {selected_fields}")
                # Update global for future use
                insurance_selected_fields = selected_fields
                
            # Fall back to attribute access if needed
            elif hasattr(st.session_state, "insurance_fields") and st.session_state.insurance_fields:
                selected_fields = list(st.session_state.insurance_fields)
                logger.info(f"[{username}] Retrieved insurance fields from session state attribute: {selected_fields}")
                # Update global for future use
                insurance_selected_fields = selected_fields
        except Exception as e:
            logger.warning(f"[{username}] Error accessing streamlit session state: {str(e)}")
    
    # 4. If still no selected fields after all attempts, use defaults
    if not selected_fields:
        selected_fields = ["Insurance Company Name", "Insurance Certificate Number", "Insurance Period"]
        logger.warning(f"[{username}] No insurance fields were found, using default fields: {selected_fields}")
        
        # Update global variable for consistency
        insurance_selected_fields = selected_fields
    
    # Log the FINAL fields that will be used
    logger.info(f"[{username}] FINAL INSURANCE FIELDS BEING USED: {selected_fields}")
    
    # Process the image if available
    if image:
        logger.info(f"[{username}] Processing insurance image: {getattr(image, 'name', 'unnamed')}")
        
        try:
            # Extract text from image
            extracted_text = extract_text_from_image(image)
            logger.info(f"[{username}] Successfully extracted text from insurance image")
            
            # Create field request string for the prompt
            field_request = "\n".join([f"{i+1}. {field}" for i, field in enumerate(selected_fields)])
            
            # Use LLM to process the extracted text with insurance specific prompting
            insurance_prompt = ChatPromptTemplate.from_messages([
                ("system", f"""You are an OCR processing assistant specialized in extracting information from automobile liability insurance certificates.
                
                Extract ONLY the following specific details from the provided text:
                {field_request}
                
                Format your response as a structured output with ONLY the requested fields:
                ```
                {"\n".join([f"{field}: [extracted {field.lower()} or 'Not found']" for field in selected_fields])}
                ```
                
                Include ONLY these extracted details in your response, nothing else.
                Do NOT include any fields that were not specifically requested.
                """),
                ("human", f"Here's the extracted text from an automobile insurance certificate:\n\n{extracted_text}"),
            ])
            
            # Process with LLM to get structured data
            response = time_llm_call(model, insurance_prompt.format(query="Process my insurance certificate"))
            raw_ocr_result = response.content
            logger.info(f"[{username}] Raw insurance OCR result: {raw_ocr_result}")
            
            # Force strict filtering to guarantee only selected fields are included
            try:
                import re
                filtered_result = ""
                for field in selected_fields:
                    pattern = fr"{re.escape(field)}:\s*([^\n]+)"
                    match = re.search(pattern, raw_ocr_result)
                    if match:
                        value = match.group(1).strip()
                        filtered_result += f"{field}: {value}\n"
                    else:
                        filtered_result += f"{field}: Not found\n"
                
                ocr_result = filtered_result
                logger.info(f"[{username}] Strictly filtered insurance OCR result: {ocr_result}")
            except Exception as e:
                logger.error(f"[{username}] Error filtering OCR result: {e}", exc_info=True)
                # Create a fallback with selected fields
                ocr_result = "\n".join([f"{field}: Not found" for field in selected_fields])
                logger.warning(f"[{username}] Using fallback OCR result due to filtering error: {ocr_result}")
        except Exception as ocr_error:
            # Handle OCR errors gracefully
            logger.error(f"[{username}] Error in OCR processing: {str(ocr_error)}")
            ocr_result = "\n".join([f"{field}: Processing error" for field in selected_fields])
            logger.warning(f"[{username}] Using error message for fields due to OCR failure")
    else:
        # Handle case where no image is provided
        logger.info(f"[{username}] No insurance image provided, using placeholder message")
        ocr_result = "Please upload your automobile liability insurance using the upload button above."
    
    # Store the result in global variable for verification agent
    latest_ocr_result = ocr_result
    logger.info(f"[{username}] Stored insurance OCR result in global variable: {ocr_result[:100]}...")
    
    # Create the response
    system_message = {
        "role": "system", 
        "content": (
            "You are a transportation assistant processing automobile liability insurance certificate information. "
            "Thank the user for providing their insurance certificate. "
            f"CRITICALLY IMPORTANT: You MUST ONLY show the following {len(selected_fields)} fields that the user selected: {', '.join(selected_fields)}. "
            "DO NOT show ANY other fields under any circumstances, even if they were extracted. "
            "Format each selected field with a bold field name followed by the value, e.g. **Field Name:** Value. "
            "Be friendly and professional, but strictly limit information to only what was requested. "
            "Any violation of this instruction would be a serious breach of user trust and privacy preferences."
        )
    }
    
    # Create a function message with the OCR result
    function_message = {
        "role": "function", 
        "name": "insurance_verification",
        "content": f"Extracted insurance details:\n{ocr_result}"
    }
    
    # Generate the response using the model
    response = time_llm_call(
        model,
        [system_message, function_message]
    )
    return response

@entrypoint()
def ocr_insurance(state):
    """Process insurance documents with OCR and extract details"""
    # Start timing
    start_time = time.time()
    agent_name = "ocr_insurance"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        messages = state['messages']
        
        # Get selected fields from the session state if available
        try:
            import streamlit as st
            selected_fields = None
            # Try dictionary access first
            if "insurance_fields" in st.session_state and st.session_state["insurance_fields"]:
                selected_fields = list(st.session_state["insurance_fields"])
                logger.info(f"{agent_name}: Got insurance fields from session state dictionary: {selected_fields}")
            # Try attribute access as fallback
            elif hasattr(st.session_state, "insurance_fields") and st.session_state.insurance_fields:
                selected_fields = list(st.session_state.insurance_fields)
                logger.info(f"{agent_name}: Got insurance fields from session state attribute: {selected_fields}")
        except Exception as e:
            logger.warning(f"{agent_name}: Error accessing session state: {str(e)}")
            selected_fields = None
        
        # Use global fields as a fallback if session state fields are not available
        if not selected_fields and insurance_selected_fields:
            selected_fields = insurance_selected_fields
            logger.info(f"{agent_name}: Using global insurance fields: {selected_fields}")
        
        # Log exactly what we're passing to the process function
        logger.info(f"{agent_name} -> process_insurance_image: Passing fields: {selected_fields}")
        
        # Process the insurance image
        ocr_response = process_insurance_image(current_img_file, model, selected_fields=selected_fields).result()
        messages = add_messages(messages, [ocr_response])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return updated state with OCR results and timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
        
    except Exception as e:
        # Log the error with timing
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}", exc_info=True)
        
        # Create an error message
        error_message = {
            "role": "assistant",
            "content": f"I'm sorry, I encountered an error processing your insurance document: {str(e)}"
        }
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Add timing even for errors
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages, "timing": timing_info}
        return result

ocr_insurance.name = "ocr_insurance"

@task
def verify_license_details(messages):
    """Verify license details against user information using LLM"""
    logger.info("Starting license verification process")
    global latest_ocr_result
    global current_document_type

    # Only verify driver licenses, skip verification for other document types
    if current_document_type != "driver_license" and current_document_type != "unknown":
        logger.info(f"Skipping verification for document type: {current_document_type}")
        verification_result = f"Verification is only applicable for driver licenses. No verification needed for {current_document_type}."
        
        # Create response with the message that verification is skipped
        system_message = {
            "role": "system",
            "content": (
                "You are a transportation assistant processing document information. "
                f"Explain that {current_document_type} documents don't require verification, "
                "and ask if they would like to continue with the transportation allowance calculation."
            )
        }
        
        # Return result without verification
        response = time_llm_call(model, [system_message] + messages)
        return response

    # 1. Extract username from conversation
    username = extract_name_from_conversation(messages)
    logger.info(f"Extracted username for verification: {username}")
    
    # 2. Get OCR result directly from the global variable
    ocr_result = latest_ocr_result
    
    if ocr_result:
        logger.info(f"Using OCR result directly from global variable: {ocr_result[:100]}...")
    else:
        # Fallback: search through messages as before
        logger.info("No OCR result in global variable, searching through messages...")
        
        for m in messages:
            content = m.content if hasattr(m, "content") else m.get("content", "")
            if isinstance(content, str) and "Extracted license details:" in content:
                ocr_result = content.replace("Extracted license details:", "").strip()
                logger.info(f"Found OCR result in message: {ocr_result[:100]}...")
                break
    
    # 3. Process the verification using LLM
    if not ocr_result:
        logger.error("Could not find OCR result")
        verification_result = "⚠️ I couldn't find your license details. Please upload your license again."
        
        # Create a simple error response
        system_message = {
            "role": "system",
            "content": (
                "You are a transportation assistant. Inform the user that their license details couldn't be found "
                "and ask them to upload their license again."
            )
        }
        response = time_llm_call(model, [
            system_message,
            {"role": "function", "name": "license_verification", "content": verification_result}
        ])
        return response
    else:
        # Check document type to adapt verification to the correct document type and selected fields
        document_type = current_document_type
        
        # Determine selected fields for verification
        selected_fields = []
        try:
            import streamlit as st
            if document_type == "driver_license" and "license_fields" in st.session_state:
                selected_fields = st.session_state["license_fields"]
            elif document_type == "vehicle_inspection" and "vehicle_fields" in st.session_state:
                selected_fields = st.session_state["vehicle_fields"]
            elif document_type == "insurance" and "insurance_fields" in st.session_state:
                selected_fields = st.session_state["insurance_fields"]
            logger.info(f"Selected fields for verification: {selected_fields}")
        except ImportError:
            logger.warning("Could not import streamlit to get field selections for verification")
        
        # Tailor verification based on document type
        if document_type == "driver_license":
            
            # Check if key verification fields were selected
            should_check_name = "Full Name" in selected_fields or not selected_fields
            should_check_expiry = "Expiry Date" in selected_fields or not selected_fields
            
            # Create system prompt for verification
            system_prompt = f"""You are a license verification system. Your job is to:
            
            {("1. Check if the user's name appears in the license name (case-insensitive)" if should_check_name else "")}
            {("2. Check if the license is expired based on the expiry date" if should_check_expiry else "")}
            
            **Name Matching Rules:**
            - The match should be case-insensitive
            - The user's name should appear as a distinct word/name in the license name
            - Example: "Bhuvith" matches with "KULAL BHUVITH GANGADHAR" - Yes
            - Example: "Tom" would match with "Tom Smith" - Yes
            - Example: "om" would not match with "Tom Smith" - No (too short/part of word)
            
            **Date Checking Rules:**
            - If the expiry date is before today's date, the license is expired
            - Handle various date formats (YYYY-MM-DD, DD-MM-YYYY, etc.)
            - If the date is unclear, err on the side of assuming it's valid
            
            After your analysis, output the EXACT following format (include the verification status emojis):
            
            ```
            verification_status: [PASS or FAIL]
                name_match: {("[true or false]" if should_check_name else "Not checked")}
                is_expired: {("[true or false]" if should_check_expiry else "Not checked")}
                license_name: {("[full name as it appears on license]" if should_check_name else "Not checked")}
                expiry_date: {("[date as it appears on license]" if should_check_expiry else "Not checked")}
            verification_message: [A friendly verification message explaining the result]
            ```
            
            The verification message should be professional and helpful:
            - If passed: "✅ License verification successful! Your license details have been verified."
            - If failed due to name: "⚠️ The name on your license doesn't match your provided name."
            - If failed due to expiry: "⚠️ Your license has expired. Please upload a valid license."
            """
            
            # Create messages for LLM input
            verification_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"""
                User's name: {username}
                Today's date: {datetime.now().strftime('%Y-%m-%d')}
                
                License details:
                {ocr_result}
                """}
            ]
            
            # Get verification result using LLM
            verification_response = time_llm_call(model, verification_messages)
            verification_result = verification_response.content
        else:
            # For non-driver license documents, create a simple message
            verification_result = f"Verification is only applicable for driver licenses. No verification needed for {current_document_type}."
            
    # 4. Create the final verification response
    system_message = {
        "role": "system",
        "content": (
            "You are a transportation assistant providing verification results. "
            "Provide a detailed explanation of the verification process that was performed. "
            "First explain what checks were performed (e.g., name matching, expiry date validation) and what fields were verified. "
            "Then, clearly state the results of each check and the overall verification status. "
            "If verification succeeded, congratulate the user, mention specifically what was verified successfully (e.g., 'Your name \"Bhuvith\" was found in the license name \"KULAL BHUVITH GANGADHAR\"', 'Your license is valid until 2027-08-06'), and suggest moving to the transportation allowance calculation. "
            "If verification failed, explain exactly why (e.g., the name didn't match, the license is expired) and ask them to upload a different license."
        )
    }
    
    # Create a function message with the verification result
    function_message = {
        "role": "function",
        "name": "license_verification",
        "content": f"Verification result:\n{verification_result}"
    }
    
    # Generate the response using the model
    response = time_llm_call(model, [system_message, function_message])
    return response

@entrypoint()
def verification_agent(state):
    # Start timing
    start_time = time.time()
    agent_name = "verification_agent"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        verification_response = verify_license_details(state['messages']).result()
        messages = add_messages(state['messages'], [verification_response])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return with timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
    except Exception as e:
        # Log error with timing
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}")
        
        # Create error message
        error_message = {
            "role": "assistant",
            "content": f"I'm sorry, I encountered an error verifying your document: {str(e)}"
        }
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Include timing info for errors too
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages}
        result["timing"] = timing_info
        return result

verification_agent.name = "verification_agent"

@task
def compliance_check(messages):
    """
    Compliance agent that collects information about car usage and calculates transportation allowance
    in a conversational way, without analysis steps.
    """
    logger.info("Starting compliance agent process")
    
    # Extract conversation content safely, handling different message types
    all_content = " ".join([
        m.content if hasattr(m, "content") else m.get("content", "")
        for m in messages
        if hasattr(m, "content") or (isinstance(m, dict) and "content" in m)
    ])
    
    # Check the conversation history to determine what we've already asked
    # This safely handles both dict messages and LangChain message objects
    has_asked_days = False
    has_asked_distance = False
    
    for m in messages:
        # Check if it's a message from the assistant/AI
        is_assistant = False
        message_content = ""
        
        if hasattr(m, "type") and m.type == "ai":
            # It's a LangChain AI message object
            is_assistant = True
            message_content = m.content
        elif hasattr(m, "role") and m.role == "assistant":
            # It's a LangChain assistant message object
            is_assistant = True
            message_content = m.content
        elif isinstance(m, dict) and m.get("role") == "assistant":
            # It's a dictionary with assistant role
            is_assistant = True
            message_content = m.get("content", "")
            
        # Now check the content of assistant messages
        if is_assistant and message_content:
            if "how many days" in message_content.lower():
                has_asked_days = True
            if "distance" in message_content.lower() and "kilometer" in message_content.lower():
                has_asked_distance = True
    
    # Construct the prompt template as a raw string to avoid Python string formatting issues
    system_prompt = r"""You are a transportation allowance calculator for a company in Japan.
    
    You are a transportation allowance calculator for a company in Japan. Your task is to guide the user through a conversation one by one, collecting the necessary information for the transportation allowance calculation.

1. **First Question**: Ask how many days the user traveled by car this month.
2. **Second Question**: If the user provides the number of days, thank them and then ask for the distance between their home and office in kilometers.
3. **Calculation**: Once both the days and distance information are provided, calculate the transportation allowance using the following formula:
   - **Allowance** = 2 × distance × days × 30 yen
   - **Explanation**: The factor of 2 accounts for round trips, distance is one-way, days are the number of days traveled, and 30 yen is the company's rate per kilometer.

### Format for the Response:
1. Recognition of the user's input.
2. Detailed calculation breakdown.
3. The total allowance amount.

The output should be professional, friendly, and conversational. Make sure to present the final result in a clean, easy-to-read format with bullet points, including:
- Number of days
- Distance
- Total allowance amount
- Calculation steps for transparency

IMPORTANT: Do not use LaTeX notation or complex mathematical formatting for calculations. Use simple, clear arithmetic:
- DO use: "2 × 15 km × 20 days × 30 yen = 18,000 yen"
- DON'T use: "[ 2 \times \text{{Distance}} = 2 \times 15 \text{{ km}} ]"

DO NOT include any gas price simulation or information about gas prices in your response.

Always use simple multiplication (×) and equals (=) symbols with regular text formatting. Present all numbers in a clear, readable format.
    """
    
    human_prompt = f"""
    Conversation history: 
    {all_content}
    
    Has already asked about days: {has_asked_days}
    Has already asked about distance: {has_asked_distance}
    
    Based on this context, determine the current stage and respond appropriately.
    """
    
    # Use a single LLM call to process the conversation based on context
    try:
        compliance_prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", human_prompt)
        ])
        
        compliance_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.7,
            openai_api_key=openai_api_key
        )
        
        compliance_response = compliance_llm.invoke(compliance_prompt.format_messages())
        compliance_result = compliance_response.content.strip()
        logger.info(f"Compliance response: {compliance_result[:100]}...")
        
        return compliance_result
    except Exception as e:
        logger.error(f"Error in compliance_check: {str(e)}", exc_info=True)
        
        # Provide a fallback response based on where we are in the conversation
        if has_asked_distance:
            # We already asked for distance, so provide a calculation with default values
            return """Thank you for providing that information. Based on the information you've provided, I'll calculate your transportation allowance.

Let me calculate your transportation allowance:
- Number of days traveled: 23 days
- Distance (one-way): 15 km
- Calculation: 2 × 15 km × 23 days × 30 yen = 20,700 yen

Your estimated transportation allowance is 20,700 yen for this month.

Would you like me to generate a comprehensive report with all your document information?"""
        elif has_asked_days:
            # We've asked about days but not distance yet
            return """Thank you for letting me know how many days you traveled. 

Now, could you please tell me the distance between your home and office in kilometers? This will help me calculate your transportation allowance accurately."""
        else:
            # We haven't asked about days yet
            return """Now that we have verified your driving license, let's calculate your transportation allowance.

Could you please tell me how many days you traveled by car this month?"""

@entrypoint()
def compliance_agent(state):
    # Start timing
    start_time = time.time()
    agent_name = "compliance_agent"
    logger.info(f"AGENT START: {agent_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Get the response from compliance_check
        compliance_response_future = compliance_check(state['messages'])
        
        # Check if it's a Future and wait for it to complete if needed
        if hasattr(compliance_response_future, 'result'):
            try:
                # Call result() method to wait for the Future to complete
                compliance_response = compliance_response_future.result()
                logger.info("Successfully resolved Future from compliance_check")
            except Exception as future_error:
                logger.error(f"Error resolving Future from compliance_check: {future_error}")
                raise
        else:
            # If it's not a Future, use it directly
            compliance_response = compliance_response_future
        
        # Create a message with the response
        compliance_message = {"role": "assistant", "content": compliance_response}
        messages = add_messages(state['messages'], [compliance_message])
        
        # Log timing information
        timing_info = log_agent_timing(agent_name, start_time)
        
        # Return with timing info
        result = {"messages": messages}
        result["timing"] = timing_info
        return result
    except Exception as e:
        # Log error with timing
        execution_time = time.time() - start_time
        logger.error(f"Error in {agent_name} after {execution_time:.2f}s: {str(e)}")
        
        # Create a descriptive error message for the user
        error_message = {
            "role": "assistant",
            "content": f"""I apologize, but I encountered an error while calculating your transportation allowance. 

Let me manually calculate it for you:
- If you traveled 23 days
- And the distance is 15 kilometers (one-way)
- The allowance would be: 2 (round trip) × 15 km × 23 days × 30 yen = 20,700 yen

Your estimated transportation allowance is 20,700 yen for this month.

Would you like me to generate a comprehensive report with all your document information?"""
        }
        
        messages = add_messages(state.get("messages", []), [error_message])
        
        # Include timing info for errors too
        timing_info = log_agent_timing(agent_name, start_time)
        result = {"messages": messages}
        result["timing"] = timing_info
        return result

compliance_agent.name = "compliance_agent"

@entrypoint()
def report_agent(state):
    """Generate a comprehensive report based on collected document data and add it to conversation."""
    logger.info("Starting report_agent function")
    
    try:
        # Generate report using the generate_report function
        report_text = generate_report(state['messages'])
        
        # Create new assistant message as a dictionary instead of AIMessage
        report_message = {"role": "assistant", "content": report_text}
        
        # Add report message to the conversation using add_messages helper
        messages = add_messages(state['messages'], [report_message])
        
        # Log completion of report generation
        logger.info("Report generated and added to conversation")
        
        # Return a dictionary with the messages key
        return {"messages": messages}
    except Exception as e:
        # Log the error
        logger.error(f"Error in report_agent: {str(e)}", exc_info=True)
        
        # Create an error message for the user
        error_message = {
            "role": "assistant",
            "content": f"I apologize, but I encountered an error while generating your report. " +
                      f"The error was: {str(e)}. " +
                      "Please try again later or contact support if the issue persists."
        }
        
        # Add the error message to the conversation
        messages = add_messages(state['messages'], [error_message])
        
        # Return the conversation with the error message
        return {"messages": messages}

report_agent.name = "report_agent"

def is_transfer_message(message):
    """Check if a message is a transfer message that shouldn't be displayed."""
    content = ""
    if hasattr(message, "content"):
        content = message.content
    elif isinstance(message, dict) and "content" in message:
        content = message["content"]
    
    # Check for transfer messages
    transfer_patterns = [
        "Successfully transferred to",
        "Transferring",
        "transferred back to",
        "Now I'll use",
        "I'll now transfer",
        "proceed to the next step",
        "I'll handle that for you",
        "Let me process that for you",
        "Let me verify",
        "I'll proceed to",
        "Moving to the next step",
        "Next, I'll calculate",
        "I will now calculate"
    ]
    
    for pattern in transfer_patterns:
        if pattern in content:
            logger.debug(f"Filtered out transfer message containing: '{pattern}'")
            return True
    
    return False

def create_configurable_workflow(selected_agents=None):
    """
    Create a supervisor workflow using only the selected agents.
    
    Args:
        selected_agents (list): List of agent names to include in the workflow.
            If None, all agents are included.
            
    Returns:
        StateGraph: The compiled workflow
    """
    logger.info(f"Creating workflow with selected agents: {selected_agents}")
    
    # Dictionary mapping agent names to agent objects
    all_agents = {
        "sql_agent": sql_agent,
        "ocr_driver_license": ocr_driver_license,
        "ocr_vehicle_inspection": ocr_vehicle_inspection, 
        "ocr_insurance": ocr_insurance,
        "verification_agent": verification_agent,
        "compliance_agent": compliance_agent,
        "report_agent": report_agent
    }
    
    # If no agents specified, use all agents
    if not selected_agents:
        selected_agents = list(all_agents.keys())
        
    # Filter the agents based on the selected list
    agents_to_use = []
    for agent_name in selected_agents:
        if agent_name in all_agents:
            agents_to_use.append(all_agents[agent_name])
            logger.info(f"Added {agent_name} to workflow")
        else:
            logger.warning(f"Agent {agent_name} not found")
    
    # Ensure we have at least one agent
    if not agents_to_use:
        logger.warning("No valid agents selected, using all agents")
        agents_to_use = list(all_agents.values())
    
    # Create dynamic prompt based on selected agents
    ocr_detection_section = ""
    document_types = []
    
    # Add driver license OCR section if enabled
    if "ocr_driver_license" in selected_agents:
        ocr_detection_section += "   - If they mention 'driving license', 'driver license', or 'driver's license': Use ocr_driver_license\n"
        document_types.append("driver license")
    
    # Add vehicle inspection OCR section if enabled
    if "ocr_vehicle_inspection" in selected_agents:
        ocr_detection_section += "   - If they mention 'vehicle inspection' or 'inspection certificate': Use ocr_vehicle_inspection\n"
        document_types.append("vehicle inspection certificate")
    
    # Add insurance OCR section if enabled
    if "ocr_insurance" in selected_agents:
        ocr_detection_section += "   - If they mention 'insurance' or 'automobile liability': Use ocr_insurance\n"
        document_types.append("automobile insurance")
    
    # Only include OCR and verification steps if there are OCR agents
    ocr_verification_steps = ""
    if any(agent for agent in selected_agents if agent.startswith("ocr_")):
        # Create the document processing section for all enabled OCR agents
        ocr_steps = f"""4. For document processing, carefully analyze the user's message to detect what type of document they mention:
{ocr_detection_section}   - You might also receive hints from the backend about which document type was uploaded"""
        
        # Only add license verification steps if driver license OCR is enabled
        verification_steps = ""
        if "ocr_driver_license" in selected_agents:
            verification_steps = """
5. After receiving driver license OCR results:
   - Show the extracted details to the user
   - IMMEDIATELY send a message saying 'Please wait while I verify your license details...'
   - After showing these two messages, AUTOMATICALLY use verification_agent without waiting for user input
   - DO NOT skip this verification step for driver licenses
6. After receiving verification results:
   - If verification fails, explain why and ask for a new license upload.
   - If verification succeeds, confirm with the user """
        
        # For other document types, just display extracted information without verification
        non_license_steps = ""
        if any(agent for agent in selected_agents if agent.startswith("ocr_") and agent != "ocr_driver_license"):
            non_license_steps = """
7. For vehicle inspection or insurance documents:
   - Show the extracted details to the user
   - No verification is needed for these documents
   - Simply present the extracted information clearly to the user
   - IMPORTANT: After ALL required documents have been processed, proceed IMMEDIATELY to the compliance agent"""
        
        # Combine all steps
        ocr_verification_steps = ocr_steps + verification_steps + non_license_steps
    
    # Create instruction to ask for specific documents based on enabled OCR agents
    document_upload_instruction = ""
    if document_types:
        # Create a numbered list of required documents in sequence
        doc_instructions = []
        for i, doc in enumerate(document_types, 1):
            doc_instructions.append(f"      {i}. '{doc}'")
        
        # Join the list with newlines for better formatting
        doc_list = "\n".join(doc_instructions)
        
        document_upload_instruction = f"""   - After showing commuting details, instruct the user to upload EACH of the following documents ONE BY ONE in this EXACT sequence:
{doc_list}
   - IMPORTANT: Require each document to be fully processed before asking for the next one
   - For driver licenses, verification is required before proceeding
   - For other documents, simply display the extracted information
   - CRITICAL: After ALL required documents have been processed, IMMEDIATELY proceed to the compliance_agent
   - Do not ask for confirmation - move to compliance_agent automatically after all documents are processed
   - If a document fails verification, ask the user to upload it again before proceeding\n"""
    
    compliance_step = """
8. IMMEDIATELY after all document processing is complete:
   - Use compliance_agent to handle transportation allowance calculation
   - The compliance agent will ask how many days they traveled by car this month
   - Then ask for the distance between home and office in kilometers
   - Finally calculate their transportation allowance based on company policy (30 yen per km)
   - Do NOT wait for user confirmation before using compliance_agent"""
    
    dynamic_supervisor_prompt = f"""You are a helpful transportation services assistant. Follow this conversation flow precisely in sequence:
1. If you don't have the user's name, ask for it first in a friendly way.
2. Once you have the name, use sql_agent to get their commuting details.
3. After receiving the SQL query results:
   - If commuting details are found, display them exactly as formatted.
{document_upload_instruction}
{ocr_verification_steps}
{compliance_step}
9. After completing the compliance step, ask the user if they would like to generate a report.
   - If the user responds affirmatively (e.g., 'yes', 'generate report', etc.), use report_agent.
   - The report will include ALL information collected throughout the conversation, including user details, commuting information, document data, and compliance calculations.
   - After using report_agent, make sure to DISPLAY THE FULL REPORT CONTENT in the chat.
   - Do NOT just acknowledge generating a report without showing it.
   - The report should be displayed in a well-formatted way directly in the conversation.
10. Maintain a conversational, helpful tone throughout.

CRITICAL INSTRUCTIONS:
- ONLY driver licenses require verification - do NOT verify vehicle inspection or insurance documents
- For driver licenses, ALWAYS trigger verification_agent after OCR processing
- For vehicle inspection and insurance documents, simply display the extracted information
- After ALL documents have been processed, IMMEDIATELY use compliance_agent without asking for confirmation
- The sequence MUST be: document processing → compliance_agent → (optional) report_agent
- Never make transitional messages like 'transferring to agent' visible to the user
- Only use report_agent when explicitly requested by the user
- When a report is generated, ALWAYS show the full report content in the chat
- The report is COMPREHENSIVE and includes ALL collected information, not just travel/commuting data
- NEVER respond with duplicate information like repeating commuting details twice

DOCUMENT PROCESSING CHECKLIST:
- Driver license: Show extracted details → Verify → Ask for next document (or move to compliance_agent)
- Vehicle inspection: Show extracted details → Ask for next document (or move to compliance_agent)
- Insurance: Show extracted details → Move to compliance_agent

Agent Usage Guide:
- For database queries about commuting details: sql_agent
"""

    # Add OCR agents to the prompt's agent usage guide only if they are enabled
    if "ocr_driver_license" in selected_agents:
        dynamic_supervisor_prompt += "- For processing driving license images: ocr_driver_license\n"
    if "ocr_vehicle_inspection" in selected_agents:
        dynamic_supervisor_prompt += "- For processing vehicle inspection certificate images: ocr_vehicle_inspection\n"
    if "ocr_insurance" in selected_agents:
        dynamic_supervisor_prompt += "- For processing automobile liability insurance images: ocr_insurance\n"
    
    # Add remaining agent usages
    dynamic_supervisor_prompt += """- For license and document verification: verification_agent
- For transportation allowance calculation: compliance_agent
- For generating comprehensive reports: report_agent
- For general conversation, respond directly."""
    
    # Create the supervisor workflow with selected agents and the dynamic prompt
    workflow = create_supervisor(
        agents_to_use,
        model=model, 
        prompt=dynamic_supervisor_prompt
    )

    # Compile the workflow with a name
    return workflow.compile(name="transportation_workflow")

# Initialize with all agents by default
app = create_configurable_workflow()

# Function to update the workflow with selected agents
def update_workflow(selected_agents):
    """
    Update the global workflow with the specified agents.
    
    Args:
        selected_agents (list): List of agent names to include
    """
    global app
    global license_selected_fields
    global vehicle_selected_fields
    global insurance_selected_fields
    
    # Force refresh selected fields from session state
    try:
        import streamlit as st
        if "license_fields" in st.session_state:
            license_selected_fields = list(st.session_state["license_fields"])
            logger.info(f"UPDATE WORKFLOW: Refreshed license fields: {license_selected_fields}")
        
        if "vehicle_fields" in st.session_state:
            vehicle_selected_fields = list(st.session_state["vehicle_fields"])
            logger.info(f"UPDATE WORKFLOW: Refreshed vehicle fields: {vehicle_selected_fields}")
        
        if "insurance_fields" in st.session_state:
            insurance_selected_fields = list(st.session_state["insurance_fields"])
            logger.info(f"UPDATE WORKFLOW: Refreshed insurance fields: {insurance_selected_fields}")
    except Exception as e:
        logger.error(f"Error refreshing selected fields in update_workflow: {str(e)}")
    
    # Create new workflow with selected agents
    app = create_configurable_workflow(selected_agents)
    logger.info(f"Workflow updated with agents: {selected_agents}")
    return app

# Update the chat_with_bot function to properly handle image files and document types
def chat_with_bot(user_message, conversation_history=None, img_file=None):
    """Process a conversation with the transportation assistant"""
    # Start timing
    start_time = time.time()
    logger.info(f"CHAT START at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Initialize conversation history if None
    if conversation_history is None:
        conversation_history = []
    
    # Create the user message and add to the conversation
    user_message_dict = {"role": "user", "content": user_message}
    conversation_history = add_messages(conversation_history, [user_message_dict])
    
    # Handle image file for OCR processing - set it globally
    global current_img_file
    global current_document_type
    global license_selected_fields
    global vehicle_selected_fields
    global insurance_selected_fields
    
    # Set the image file for processing
    current_img_file = img_file
    
    # Try to determine document type from the message if not already set
    if not current_document_type and "uploaded" in user_message.lower():
        if "driving license" in user_message.lower() or "driver license" in user_message.lower() or "driver's license" in user_message.lower():
            current_document_type = "driver_license"
            logger.info(f"Document type detected from message: driver_license")
        elif "vehicle inspection" in user_message.lower() or "inspection certificate" in user_message.lower():
            current_document_type = "vehicle_inspection"
            logger.info(f"Document type detected from message: vehicle_inspection")
        elif "insurance" in user_message.lower() or "automobile liability" in user_message.lower():
            current_document_type = "insurance"
            logger.info(f"Document type detected from message: insurance")
    
    # Track what documents have been processed in this conversation
    processed_documents = []
    for msg in conversation_history:
        content = ""
        if hasattr(msg, "content"):
            content = msg.content
        elif isinstance(msg, dict) and "content" in msg:
            content = msg.get("content", "")
            
        if "License Number:" in content and "Full Name:" in content:
            if "driver_license" not in processed_documents:
                processed_documents.append("driver_license")
                logger.info("Detected driver_license has been processed")
                
        if "License Plate Number:" in content and "Vehicle Model:" in content:
            if "vehicle_inspection" not in processed_documents:
                processed_documents.append("vehicle_inspection")
                logger.info("Detected vehicle_inspection has been processed")
                
        if "Insurance Company Name:" in content or "Policy Number:" in content:
            if "insurance" not in processed_documents:
                processed_documents.append("insurance")
                logger.info("Detected insurance has been processed")
    
    logger.info(f"Documents processed in this conversation: {processed_documents}")
    
    # IMPORTANT: ALWAYS refresh selected fields from Streamlit session state before processing each message
    try:
        import streamlit as st
        
        # Log all session state keys for debugging
        logger.info(f"SESSION STATE KEYS in chat_with_bot: {list(st.session_state.keys())}")
        
        # First check if session state is available
        if "license_fields" in st.session_state:
            # Update license fields if available in session state and not empty
            if st.session_state["license_fields"]:
                license_selected_fields = list(st.session_state["license_fields"])
                logger.info(f"CHAT BOT: Updated license fields from session state: {license_selected_fields}")
            else:
                logger.warning("License fields in session state are empty, using defaults if needed")
                
        # Update vehicle fields if available and not empty
        if "vehicle_fields" in st.session_state:
            if st.session_state["vehicle_fields"]:
                vehicle_selected_fields = list(st.session_state["vehicle_fields"])
                logger.info(f"CHAT BOT: Updated vehicle fields from session state: {vehicle_selected_fields}")
            else:
                logger.warning("Vehicle fields in session state are empty, using defaults if needed")
                
        # Update insurance fields if available and not empty
        if "insurance_fields" in st.session_state:
            if st.session_state["insurance_fields"]:
                insurance_selected_fields = list(st.session_state["insurance_fields"])
                logger.info(f"CHAT BOT: Updated insurance fields from session state: {insurance_selected_fields}")
            else:
                logger.warning("Insurance fields in session state are empty, using defaults if needed")
        
        # Force the selected fields into the current document type global variables
        if current_document_type == "driver_license" and license_selected_fields:
            logger.info(f"Setting document-specific fields for driver_license: {license_selected_fields}")
        elif current_document_type == "vehicle_inspection" and vehicle_selected_fields:
            logger.info(f"Setting document-specific fields for vehicle_inspection: {vehicle_selected_fields}")
        elif current_document_type == "insurance" and insurance_selected_fields:
            logger.info(f"Setting document-specific fields for insurance: {insurance_selected_fields}")
            
    except Exception as e:
        logger.error(f"Error accessing session state in chat_with_bot: {str(e)}", exc_info=True)
    
    # Log information about the request
    if img_file:
        logger.info(f"Image file provided for processing: {getattr(img_file, 'name', 'unnamed')}, size: {len(img_file.getvalue())}")
        logger.info(f"Document type detected: {current_document_type}")
        
        # Log the fields that will be used for this document
        if current_document_type == "driver_license":
            logger.info(f"License fields that will be used: {license_selected_fields}")
        elif current_document_type == "vehicle_inspection":
            logger.info(f"Vehicle fields that will be used: {vehicle_selected_fields}")
        elif current_document_type == "insurance":
            logger.info(f"Insurance fields that will be used: {insurance_selected_fields}")
    else:
        logger.info("No image file provided")
    
    logger.info(f"Processing message: '{user_message}'")
    
    try:
        # Process the conversation through the workflow
        result = app.invoke({
            "messages": conversation_history
        })
        
        # Log completion time
        end_time = time.time()
        total_duration = end_time - start_time
        logger.info(f"CHAT COMPLETION: Total processing time: {total_duration:.2f} seconds")
        
        # Ensure result messages are in a standard format that can be displayed
        # Extract new messages that should be displayed in the chat
        new_display_messages = extract_display_messages(result["messages"], len(conversation_history) - 1)
        
        # Log timing information but don't add it to the chat response
        if new_display_messages:
            chat_timing = {
                "agent": "full_conversation",
                "execution_time_seconds": total_duration,
                "execution_time_ms": total_duration * 1000,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            # Log the timing information instead of adding it to the message
            logger.info(f"CHAT TIMING: {json.dumps(chat_timing, default=str)}")
            # DO NOT add timing to the displayed message
        
        # Return both the full conversation history and the new messages to display
        return result["messages"], new_display_messages
    except Exception as e:
        # Handle errors gracefully
        logger.error(f"Error in chat_with_bot: {e}", exc_info=True)
        error_msg = {"role": "assistant", "content": f"I'm sorry, I encountered an error: {str(e)}"}
        
        # Log completion time even for errors
        end_time = time.time()
        total_duration = end_time - start_time
        logger.info(f"CHAT ERROR: Total processing time until error: {total_duration:.2f} seconds")
        
        return conversation_history + [error_msg], [error_msg]

def extract_display_messages(messages, start_index=0):
    """
    Extract new messages from the result that should be displayed in the chat UI.
    
    This function identifies which messages should be displayed to the user and filters out:
    - Function call messages
    - Internal system messages
    - Transfer messages between agents
    
    Args:
        messages (list): The messages from the invoke result
        start_index (int): The index to start from, so we don't repeat messages
        
    Returns:
        list: Display-friendly messages for the chat UI with timing info if available
    """
    display_messages = []
    timing_info = {}
    
    # First check if there's timing info in the result
    if isinstance(messages, dict) and "messages" in messages and "timing" in messages:
        timing_info = messages.get("timing", {})
        messages = messages.get("messages", [])
        
        # Log the timing info instead of adding it to the message
        if timing_info:
            logger.info(f"AGENT TIMING: {json.dumps(timing_info, default=str)}")
    
    # Ensure start_index is within bounds
    if not messages or start_index >= len(messages):
        return display_messages
    
    # Skip all messages up to the start_index
    for i in range(start_index, len(messages)):
        message = messages[i]
        
        # Skip non-display messages
        if is_function_message(message) or is_system_message(message) or is_transfer_message(message):
            continue
            
        # Convert to standard format if needed
        display_message = format_message_for_display(message)
        if display_message:
            display_messages.append(display_message)
    
    # DO NOT add timing information to the last message
    
    return display_messages

def is_function_message(message):
    """Check if a message is a function message that shouldn't be displayed directly."""
    if isinstance(message, dict) and message.get("role") == "function":
        return True
    if hasattr(message, "role") and message.role == "function":
        return True
    return False

def is_system_message(message):
    """Check if a message is a system message that shouldn't be displayed directly."""
    if isinstance(message, dict) and message.get("role") == "system":
        return True
    if hasattr(message, "role") and message.role == "system":
        return True
    return False

def is_transfer_message(message):
    """Check if a message is a transfer message that shouldn't be displayed."""
    content = ""
    if hasattr(message, "content"):
        content = message.content
    elif isinstance(message, dict) and "content" in message:
        content = message["content"]
    
    # Check for transfer messages
    transfer_patterns = [
        "Successfully transferred to",
        "Transferring",
        "transferred back to",
        "Now I'll use",
        "I'll now transfer",
        "proceed to the next step",
        "I'll handle that for you",
        "Let me process that for you",
        "Let me verify",
        "I'll proceed to",
        "Moving to the next step",
        "Next, I'll calculate",
        "I will now calculate"
    ]
    
    for pattern in transfer_patterns:
        if pattern in content:
            logger.debug(f"Filtered out transfer message containing: '{pattern}'")
            return True
    
    return False

def format_message_for_display(message):
    """Format a message for display in the chat interface."""
    # Handle different message types
    if hasattr(message, "type"):
        # LangChain message object
        if message.type == "human":
            return {"role": "user", "content": message.content}
        elif message.type == "ai":
            return {"role": "assistant", "content": format_assistant_content(message.content)}
    elif hasattr(message, "content") and hasattr(message, "role"):
        # Handle langchain legacy message objects (HumanMessage, AIMessage)
        if "human" in str(message.__class__).lower():
            return {"role": "user", "content": message.content}
        elif "ai" in str(message.__class__).lower():
            return {"role": "assistant", "content": format_assistant_content(message.content)}
        # Direct access to role
        elif message.role == "user":
            return {"role": "user", "content": message.content}
        elif message.role == "assistant":
            return {"role": "assistant", "content": format_assistant_content(message.content)}
    elif isinstance(message, dict):
        # Dictionary message object
        if message.get("role") == "user":
            return {"role": "user", "content": message.get("content", "")}
        elif message.get("role") == "assistant":
            content = message.get("content", "")
            # Handle situation where content is None or empty
            if not content:
                return None
            return {"role": "assistant", "content": format_assistant_content(content)}
    
    # If we can't determine the type but it has content, return it as assistant message
    if hasattr(message, "content") and message.content:
        return {"role": "assistant", "content": format_assistant_content(message.content)}
    
    # Handle case where we have a string directly
    if isinstance(message, str) and message.strip():
        return {"role": "assistant", "content": format_assistant_content(message)}
    
    return None

def format_assistant_content(content):
    """Format assistant content for better display."""
    if not content:
        return ""
        
    # Enhance the display of specific information types
    if "• User:" in content or "commuting details" in content.lower():
        # Format commuting details - but only if not already formatted
        if not content.startswith("Here are your commuting details"):
            # Preserve the original bulleted format from SQL agent
            formatted_content = content
            if "Here are the commuting details for user" in content:
                # Extract just the bulleted part
                bullet_start = content.find("• User:")
                if bullet_start != -1:
                    formatted_content = content[bullet_start:]
            
            content = f"Here are your commuting details:\n\n{formatted_content}"
        
    if ("License Number:" in content and "Name:" in content) or "extracted license details" in content.lower():
        # Format license details in a structured way - but only if not already formatted
        if not content.startswith("I've extracted your license details"):
            content = f"I've extracted your license details:\n\n{content}"
        
    if "✅ License verification" in content or "license verification successful" in content.lower():
        # Format successful verification prominently
        if not content.startswith("**VERIFICATION RESULT**"):
            content = f"**VERIFICATION RESULT**\n{content}"
        
    if "⚠️" in content:
        # Format warning messages prominently
        if not content.startswith("**ATTENTION REQUIRED**"):
            content = f"**ATTENTION REQUIRED**\n{content}"
        
    # Check if this is a report (contains report-specific headings)
    report_indicators = ["Transportation Service Report", "Transportation Report", "# User Information", "# Commuting Details"]
    if any(indicator in content for indicator in report_indicators):
        # Add special formatting for reports
        if not content.startswith("**TRANSPORTATION REPORT**"):
            content = f"**TRANSPORTATION REPORT**\n\n{content}"
        
    return content

# Example usage
if __name__ == "__main__":
    conversation = []
    display_messages = []
    
    print("Starting conversation with the transportation assistant...")
    conversation, new_messages = chat_with_bot("Hello, I need help with my commuting details", conversation)
    
    # Display the new messages
    for msg in new_messages:
        if msg["role"] == "user":
            print(f"\nYou: {msg['content']}")
        else:
            print(f"\nAssistant: {msg['content']}")
    
    # Continue the conversation based on user input
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nAssistant: Thank you for using our service. Goodbye!")
            break
            
        # Check if this is an image upload (in a real implementation, you'd detect this)
        img_file = None
        if "upload" in user_input.lower() or "license" in user_input.lower():
            print("\nSystem: [Simulating image upload...]")
            # In a real implementation, you'd capture the image file here
        
        conversation, new_messages = chat_with_bot(user_input, conversation, img_file)
        
        # Display only the new messages
        for msg in new_messages:
            if msg["role"] == "user":
                # Already displayed when the user entered it
                pass
            else:
                print(f"\nAssistant: {msg['content']}")

# Helper function for timing agent processing
def log_agent_timing(agent_name, start_time):
    """Log the execution time of an agent and return timing info"""
    global current_llm_timings
    global llm_call_count
    global total_llm_time
    global global_timing_data
    
    end_time = time.time()
    execution_time = end_time - start_time
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Create timing info dictionary with more detailed information
    timing_info = {
        "agent": agent_name,
        "timestamp": timestamp,
        "execution_time_seconds": execution_time,
        "execution_time_ms": execution_time * 1000,
        "start_time": start_time,
        "end_time": end_time
    }
    
    # Include LLM timing information
    if llm_call_count > 0:
        timing_info["llm_timing"] = {
            "call_count": llm_call_count,
            "total_duration_seconds": total_llm_time,
            "average_duration_seconds": total_llm_time / llm_call_count if llm_call_count > 0 else 0,
            "total_duration_ms": total_llm_time * 1000,
            "average_duration_ms": (total_llm_time * 1000) / llm_call_count if llm_call_count > 0 else 0,
            "calls": current_llm_timings
        }
    else:
        # No LLM calls were made
        timing_info["llm_timing"] = {
            "call_count": 0,
            "total_duration_seconds": 0,
            "average_duration_seconds": 0,
            "total_duration_ms": 0,
            "average_duration_ms": 0,
            "calls": []
        }
    
    # Add the timing information to the global tracking list
    global_timing_data.append(timing_info)
    
    # Log detailed timing information
    # Log detailed timing information
    logger.info(f"AGENT TIMING: {agent_name} completed in {execution_time:.2f} seconds ({execution_time * 1000:.0f}ms)")
    
    if llm_call_count > 0:
        logger.info(f"LLM STATS: {llm_call_count} calls, total time: {total_llm_time:.2f}s, average: {total_llm_time/llm_call_count:.2f}s")
    
    # Reset the global tracking variables for the next agent
    current_llm_timings = []
    llm_call_count = 0
    total_llm_time = 0
    
    return timing_info

def format_timing_info(timing_info):
    """Format timing information for display in chat interface"""
    if not timing_info:
        return ""
    
    # Format the agent execution time
    formatted_info = (
        f"\n\n⏱️ **PROCESSING STATS**\n"
        f"**Agent:** {timing_info.get('agent', 'unknown')}\n"
        f"**Total execution time:** {timing_info.get('execution_time_seconds', 0):.2f} seconds\n"
    )
    
    # Add LLM response time statistics if available
    if "llm_timing" in timing_info:
        llm_times = timing_info["llm_timing"]
        if llm_times.get("call_count", 0) > 0:
            formatted_info += (
                f"**LLM calls:** {llm_times.get('call_count', 0)}\n"
                f"**Total LLM time:** {llm_times.get('total_duration_seconds', 0):.2f} seconds\n"
                f"**Average LLM response time:** {llm_times.get('average_duration_seconds', 0):.2f} seconds\n"
                f"**LLM time percentage:** {(llm_times.get('total_duration_seconds', 0) / timing_info.get('execution_time_seconds', 1) * 100):.1f}%\n"
            )
    
    # Add timestamp
    formatted_info += f"**Processed at:** {timing_info.get('timestamp', 'unknown')}"
    
    return formatted_info

def add_timing_to_response(messages, timing_info):
    """
    Previously added timing information to the last assistant message.
    Now just logs the timing info and returns the messages unchanged.
    """
    if not timing_info:
        return messages
        
    # Log the timing info instead of adding it to the message
    logger.info(f"TIMING INFO (not displayed to user): {json.dumps(timing_info, default=str)}")
    
    # Return messages unchanged - do not add timing info
    return messages

def generate_report(messages):
    """
    Generate a comprehensive report based on the conversation data.
    This function extracts all the necessary information from the conversation
    and structures it into a report format, including ONLY the fields the user selected.
    """
    global global_timing_data  # Access global timing data
    
    logger.info("Starting generate_report function")
    
    # Track which document types have been processed and their extracted fields
    document_data = {
        "driver_license": {},
        "vehicle_inspection": {},
        "insurance": {}
    }
    
    # Get user info from conversation
    user_info = {
        "name": None,
        "commuting_details": {},
        "other_information": []
    }
    
    # Get selected fields from session state
    selected_license_fields = []
    selected_vehicle_inspection_fields = []
    selected_insurance_fields = []
    
    try:
        # Try to import streamlit safely
        try:
            import streamlit as st
            has_streamlit = True
        except (ImportError, ModuleNotFoundError):
            logger.warning("Streamlit module not available, using default fields")
            has_streamlit = False
        
        # Only try to access session state if streamlit is available
        if has_streamlit and 'session_state' in dir(st):
            if st.session_state.get("license_fields") is not None:
                selected_license_fields = list(st.session_state["license_fields"])
                logger.info(f"Selected license fields: {selected_license_fields}")
            
            if st.session_state.get("vehicle_fields") is not None:
                selected_vehicle_inspection_fields = list(st.session_state["vehicle_fields"])
                logger.info(f"Selected vehicle inspection fields: {selected_vehicle_inspection_fields}")
            
            if st.session_state.get("insurance_fields") is not None:
                selected_insurance_fields = list(st.session_state["insurance_fields"])
                logger.info(f"Selected insurance fields: {selected_insurance_fields}")
        else:
            logger.warning("Streamlit session not available, using default fields")
    except Exception as e:
        logger.error(f"Error getting selected fields from session state: {e}")
    
    # Set default fields if we couldn't get them from the session state
    if not selected_license_fields:
        selected_license_fields = ["Name", "Date of Birth", "License Number", "Address"]
        logger.info(f"Using default license fields: {selected_license_fields}")
    
    if not selected_vehicle_inspection_fields:
        selected_vehicle_inspection_fields = ["License Plate Number", "Vehicle Model", "Expiration Date"]
        logger.info(f"Using default vehicle inspection fields: {selected_vehicle_inspection_fields}")
    
    if not selected_insurance_fields:
        selected_insurance_fields = ["Policy Number", "Insured Name", "Expiration Date"]
        logger.info(f"Using default insurance fields: {selected_insurance_fields}")
    
    # Extract username from conversation
    username = extract_name_from_conversation(messages)
    if username and username != "User":
        user_info["name"] = username
    
    # Process messages to extract all relevant information
    full_conversation_text = ""
    
    # Track which document types have been processed
    processed_document_types = set()
    
    for i, message in enumerate(messages):
        # Get message content safely
        content = ""
        if hasattr(message, "content"):
            content = message.content
        elif isinstance(message, dict) and "content" in message:
            content = message.get("content", "")
        
        if not content:
            continue
        
        # Add to full conversation text for context
        full_conversation_text += content + "\n\n"
        
        # Check for driver license data
        if "Driver's License Details" in content or "Driver License Details" in content:
            document_data["driver_license"] = extract_fields_from_message(content, selected_license_fields)
            processed_document_types.add("driver_license")
            logger.info(f"Extracted driver license data: {document_data['driver_license']}")
        
        # Check for vehicle inspection data
        if "Vehicle Inspection Certificate Details" in content:
            document_data["vehicle_inspection"] = extract_fields_from_message(content, selected_vehicle_inspection_fields)
            processed_document_types.add("vehicle_inspection")
            logger.info(f"Extracted vehicle inspection data: {document_data['vehicle_inspection']}")
        
        # Check for insurance data
        if "Insurance Policy Details" in content:
            document_data["insurance"] = extract_fields_from_message(content, selected_insurance_fields)
            processed_document_types.add("insurance")
            logger.info(f"Extracted insurance data: {document_data['insurance']}")
        
        # Check for commuting details
        if "• User:" in content and "• Mode of Transport:" in content:
            # Extract commuting details
            commuting_pattern = r"• ([^:]+):\s*([^\n]+)"
            commuting_matches = re.finditer(commuting_pattern, content)
            for match in commuting_matches:
                key = match.group(1).strip()
                value = match.group(2).strip()
                user_info["commuting_details"][key] = value
            logger.info(f"Extracted commuting details: {user_info['commuting_details']}")
        
        # Capture other potentially important information
        message_role = ""
        if isinstance(message, dict) and "role" in message:
            message_role = message.get("role", "")
        elif hasattr(message, "role"):
            message_role = message.role
            
        if message_role == "assistant":
            # Check if this contains important information but isn't already captured
            important_keywords = ["complete", "confirm", "verify", "calculation", "allowance", "commuting"]
            if any(keyword in content.lower() for keyword in important_keywords) and "details:" not in content.lower():
                user_info["other_information"].append(content)
    
    # Extract compliance-related information like days and distance
    compliance_data = extract_compliance_data(messages)
    
    # Process timing information for the report
    timing_section = ""
    if global_timing_data:
        # Format timing data for the report
        timing_section = "# Performance Metrics\n\n"
        
        # Calculate total processing time across agents
        total_time = sum(entry.get("execution_time_seconds", 0) for entry in global_timing_data)
        timing_section += f"Total processing time: {total_time:.2f} seconds\n\n"
        
        # Add table of agent processing times
        timing_section += "## Agent Processing Times\n\n"
        timing_section += "| Agent | Duration (seconds) | Timestamp |\n"
        timing_section += "| --- | --- | --- |\n"
        
        for entry in global_timing_data:
            agent_name = entry.get("agent", "Unknown")
            duration = entry.get("execution_time_seconds", 0)
            timestamp = entry.get("timestamp", "Unknown")
            timing_section += f"| {agent_name} | {duration:.2f} | {timestamp} |\n"
        
        # Add LLM call statistics if available
        llm_calls = [entry for entry in global_timing_data if "llm_timing" in entry and entry["llm_timing"].get("call_count", 0) > 0]
        if llm_calls:
            timing_section += "\n## LLM API Call Statistics\n\n"
            timing_section += "| Agent | Total LLM Calls | Avg Response Time (sec) | Total LLM Time (sec) |\n"
            timing_section += "| --- | --- | --- | --- |\n"
            
            for entry in llm_calls:
                agent_name = entry.get("agent", "Unknown")
                llm_data = entry["llm_timing"]
                calls = llm_data.get("call_count", 0)
                avg_time = llm_data.get("average_duration_seconds", 0)
                total_llm_time = llm_data.get("total_duration_seconds", 0)
                
                timing_section += f"| {agent_name} | {calls} | {avg_time:.2f} | {total_llm_time:.2f} |\n"
    
    # Generate the report using GPT to structure and format it nicely
    try:
        # Prepare document sections based on what was processed
        document_sections = ""
        
        # Only include sections for document types that were actually processed
        if "driver_license" in processed_document_types:
            document_sections += f"""
Driver's License Information:
{json.dumps(document_data["driver_license"], indent=2)}
"""
        
        if "vehicle_inspection" in processed_document_types:
            document_sections += f"""
Vehicle Inspection Certificate Information:
{json.dumps(document_data["vehicle_inspection"], indent=2)}
"""
        
        if "insurance" in processed_document_types:
            document_sections += f"""
Insurance Policy Information:
{json.dumps(document_data["insurance"], indent=2)}
"""
        
        # If no documents were processed, add a note
        if not processed_document_types:
            document_sections = "No document information was processed."
        
        report_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a professional report writer. Your task is to create a comprehensive, well-structured report based on ALL the provided data, not just the travel or commuting information.

The report should include ONLY the fields and information that were explicitly provided in the input data. DO NOT make up or infer any additional information.

Format the report in a clean, professional style with appropriate headings and sections including but not limited to:
1. User Information 
2. Driver's License Information (if provided)
3. Vehicle Inspection Certificate Information (if provided)
4. Insurance Policy Information (if provided)
5. Commuting Details (if provided)
6. Commuting Allowance Calculation (if provided)
7. System Performance Metrics (if provided)
8. Summary of Important Information

For each section, include ONLY the information that was provided in the input data. If a section has no data, include the heading but state "No data provided" beneath it.

IMPORTANT: This is an official document, so the tone should be formal and professional, suitable for corporate documentation."""),
            ("human", f"""
Please generate a comprehensive report based on ALL the following information:

User Information:
Name: {user_info["name"] if user_info["name"] else "Not provided"}

Commuting Details:
{json.dumps(user_info["commuting_details"], indent=2)}

{document_sections}

Commuting Allowance Information:
{json.dumps(compliance_data, indent=2)}

Additional Important Information:
{json.dumps(user_info["other_information"], indent=2) if user_info["other_information"] else "No additional information."}

System Performance Metrics:
{timing_section}

IMPORTANT: Include ONLY the information shown above. DO NOT invent or infer any additional information. Create a well-structured, professional report that captures ALL the information provided, not just focusing on commuting or travel data.

IMPORTANT: For calculation values like total allowance, present the numbers in a clear, readable format (e.g., "16,560 yen" instead of scientific notation). Calculations should be shown in a simple format without LaTeX notation or overly complex formatting.
""")
        ])
        
        report_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3,
            openai_api_key=openai_api_key
        )
        
        report_response = report_llm.invoke(report_prompt.format_messages())
        report_text = report_response.content.strip()
        logger.info(f"Generated report successfully ({len(report_text)} chars)")
        return report_text
    except Exception as e:
        logger.error(f"Error generating report: {e}")
        return "Error generating report. Please try again later."


def extract_fields_from_message(message_content, selected_fields):
    """
    Extract selected fields from a message content string.
    Only extracts fields that match the selected_fields list.
    """
    extracted_data = {}
    
    if not selected_fields:
        logger.warning("No selected fields provided for extraction")
        return extracted_data
    
    try:
        # Look for pattern: Field: Value
        pattern = r'(?:\*\*)?([^:]+)(?:\*\*)?\s*:\s*([^\n]+)'
        matches = re.finditer(pattern, message_content)
        
        for match in matches:
            field = match.group(1).strip()
            value = match.group(2).strip()
            
            # Only include fields that are in the selected_fields list
            if any(selected_field in field for selected_field in selected_fields):
                extracted_data[field] = value
                logger.debug(f"Extracted field: {field} = {value}")
    
    except Exception as e:
        logger.error(f"Error extracting fields from message: {e}")
    
    # Check which selected fields weren't found and log them
    found_fields = set(extracted_data.keys())
    for selected_field in selected_fields:
        if not any(selected_field in field for field in found_fields):
            logger.warning(f"Selected field '{selected_field}' not found in message")
    
    return extracted_data


def extract_compliance_data(messages):
    """Extract compliance-related data from the conversation, like days traveled and distance."""
    logger.info("Starting extract_compliance_data with LLM approach")
    
    # Import required modules
    import re
    import json
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    
    compliance_data = {
        "days_traveled": None,
        "distance_km": None,
        "allowance_amount": None,
        "gas_price": None
    }
    
    # Collect all relevant message content
    conversation_text = ""
    for message in messages:
        # Get message content safely
        content = ""
        if hasattr(message, "content"):
            content = message.content
        elif isinstance(message, dict) and "content" in message:
            content = message.get("content", "")
        
        if content:
            conversation_text += content + "\n\n"
    
    if not conversation_text.strip():
        logger.warning("No conversation text found to extract compliance data")
        return compliance_data
    
    try:
        # Get the OpenAI API key from environment
        openai_api_key = os.environ.get("OPENAI_API_KEY", "")
        
        # Try to extract using LLM
        extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a data extraction specialist. Extract the following information from the conversation text:
1. The number of days the user traveled or commuted by car
2. The distance in kilometers between their home and office
3. The allowance amount in yen calculated
4. The gas/gasoline price in yen per liter

Return ONLY a JSON object with these fields:
{
  "days_traveled": <integer or null>,
  "distance_km": <float or null>,
  "allowance_amount": <integer or null>,
  "gas_price": <float or null>
}

For any value not found in the text, use null. DO NOT make up values or include explanations.
ONLY return the JSON object, nothing else."""),
            ("human", f"Here is the conversation text:\n\n{conversation_text}")
        ])
        
        extraction_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            openai_api_key=openai_api_key
        )
        
        # Extract the compliance data using the LLM
        extraction_response = extraction_llm.invoke(extraction_prompt.format_messages())
        extraction_text = extraction_response.content.strip()
        
        logger.info(f"LLM extraction response: {extraction_text[:100]}...")
        
        # Try to find a JSON object in the response using a more robust regex
        try:
            # First try to parse the entire text as JSON
            try:
                extracted_data = json.loads(extraction_text)
                logger.info("Successfully parsed entire response as JSON")
            except json.JSONDecodeError:
                # If that fails, try to extract a JSON object using regex
                json_match = re.search(r'({[^{}]*"days_traveled"[^{}]*})', extraction_text, re.DOTALL)
                if not json_match:
                    json_match = re.search(r'({[\s\S]*})', extraction_text, re.DOTALL)
                
                if json_match:
                    json_str = json_match.group(1)
                    logger.info(f"Extracted JSON string: {json_str}")
                    extracted_data = json.loads(json_str)
                else:
                    raise ValueError("No JSON object found in response")
            
            # Update our compliance data with the extracted values
            for key in compliance_data:
                if key in extracted_data and extracted_data[key] is not None:
                    compliance_data[key] = extracted_data[key]
            
            logger.info(f"Successfully extracted compliance data using LLM: {compliance_data}")
        except Exception as e:
            logger.error(f"Failed to parse JSON from LLM response: {e}")
            logger.info("Falling back to regex pattern extraction")
            compliance_data = extract_compliance_data_regex(messages)
    except Exception as e:
        logger.error(f"Error in LLM-based compliance data extraction: {e}")
        logger.info("Falling back to regex pattern extraction due to LLM error")
        compliance_data = extract_compliance_data_regex(messages)
    
    logger.info(f"Final extracted compliance data: {compliance_data}")
    return compliance_data

def extract_compliance_data_regex(messages):
    """Fallback method to extract compliance data using regex patterns."""
    import re
    
    compliance_data = {
        "days_traveled": None,
        "distance_km": None,
        "allowance_amount": None,
        "gas_price": None
    }
    
    # Process messages to find compliance data
    days_pattern = r"(?:traveled|commuted|used\s+car)\s+(\d+)\s+days"
    distance_pattern = r"distance\s+(?:is|of)\s+(\d+(?:\.\d+)?)\s*(?:km|kilometers)"
    allowance_pattern = r"(?:total\s+allowance|allowance\s+amount)\s*[:=]\s*(\d+(?:,\d+)?)\s*yen"
    gas_pattern = r"(?:gas|gasoline)\s+price\s*[:=]\s*(\d+(?:\.\d+)?)\s*yen"
    
    for message in messages:
        # Get message content safely
        content = ""
        if hasattr(message, "content"):
            content = message.content
        elif isinstance(message, dict) and "content" in message:
            content = message.get("content", "")
        
        if not content:
            continue
        
        # Search for patterns
        days_match = re.search(days_pattern, content.lower())
        if days_match and compliance_data["days_traveled"] is None:
            compliance_data["days_traveled"] = int(days_match.group(1))
        
        distance_match = re.search(distance_pattern, content.lower())
        if distance_match and compliance_data["distance_km"] is None:
            compliance_data["distance_km"] = float(distance_match.group(1))
        
        allowance_match = re.search(allowance_pattern, content.lower())
        if allowance_match and compliance_data["allowance_amount"] is None:
            allowance_amount = allowance_match.group(1).replace(",", "")
            compliance_data["allowance_amount"] = int(allowance_amount)
        
        gas_match = re.search(gas_pattern, content.lower())
        if gas_match and compliance_data["gas_price"] is None:
            compliance_data["gas_price"] = float(gas_match.group(1))
    
    # Log what we found
    logger.info(f"Extracted compliance data using regex: {compliance_data}")
    return compliance_data

# Add after the format_timing_info function, around line 2317

def display_all_timing_data():
    """Format and display the full timing information from all agents"""
    global global_timing_data
    
    if not global_timing_data:
        return "No timing data available yet."
    
    # Start with a header
    formatted_output = "# 📊 Complete Processing Timing Data\n\n"
    
    # Calculate overall stats
    total_time = sum(entry.get("execution_time_seconds", 0) for entry in global_timing_data)
    total_llm_calls = sum(entry.get("llm_timing", {}).get("call_count", 0) for entry in global_timing_data)
    total_llm_time = sum(entry.get("llm_timing", {}).get("total_duration_seconds", 0) for entry in global_timing_data)
    
    # Add summary
    formatted_output += f"## Summary\n\n"
    formatted_output += f"- **Total agents executed:** {len(global_timing_data)}\n"
    formatted_output += f"- **Total execution time:** {total_time:.2f} seconds\n"
    formatted_output += f"- **Total LLM API calls:** {total_llm_calls}\n"
    formatted_output += f"- **Total LLM processing time:** {total_llm_time:.2f} seconds\n"
    formatted_output += f"- **LLM time percentage:** {(total_llm_time / total_time * 100) if total_time > 0 else 0:.1f}%\n\n"
    
    # Add detailed breakdown
    formatted_output += f"## Agent-by-Agent Breakdown\n\n"
    
    for i, entry in enumerate(global_timing_data, 1):
        agent_name = entry.get("agent", "Unknown")
        duration = entry.get("execution_time_seconds", 0)
        timestamp = entry.get("timestamp", "Unknown")
        
        formatted_output += f"### {i}. {agent_name}\n\n"
        formatted_output += f"- **Executed at:** {timestamp}\n"
        formatted_output += f"- **Duration:** {duration:.2f} seconds\n"
        
        # Add LLM details if available
        if "llm_timing" in entry and entry["llm_timing"].get("call_count", 0) > 0:
            llm_data = entry["llm_timing"]
            calls = llm_data.get("call_count", 0)
            avg_time = llm_data.get("average_duration_seconds", 0)
            total_llm_time = llm_data.get("total_duration_seconds", 0)
            
            formatted_output += f"- **LLM calls:** {calls}\n"
            formatted_output += f"- **Average LLM response time:** {avg_time:.2f} seconds\n"
            formatted_output += f"- **Total LLM time:** {total_llm_time:.2f} seconds\n"
            formatted_output += f"- **LLM time percentage:** {(total_llm_time / duration * 100) if duration > 0 else 0:.1f}%\n"
            
            # Add details of individual LLM calls if available
            if "calls" in llm_data and llm_data["calls"]:
                formatted_output += "\n#### Individual LLM Calls\n\n"
                formatted_output += "| Call # | Duration (sec) | Tokens | Model |\n"
                formatted_output += "| --- | --- | --- | --- |\n"
                
                for j, call in enumerate(llm_data["calls"], 1):
                    call_duration = call.get("duration_seconds", 0)
                    tokens = call.get("total_tokens", "N/A")
                    model = call.get("model", "Unknown")
                    formatted_output += f"| {j} | {call_duration:.2f} | {tokens} | {model} |\n"
        
        formatted_output += "\n---\n\n"
    
    return formatted_output