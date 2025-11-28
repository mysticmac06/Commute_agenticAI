import streamlit as st
from app1 import chat_with_bot, update_workflow
import io
from dotenv import load_dotenv
import logging
import os
import time

# Configure logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("streamlit_app")

# Load environment variables
load_dotenv()

# Set page config with wide layout
st.set_page_config(
    page_title="Transportation Assistant",
    page_icon="🚗",
    layout="wide"
)

# Define a callback for when files are uploaded
def handle_upload(file, document_type):
    if not file:
        return
        
    logger.info(f"File uploaded: {file.name}, type: {document_type}, size: {len(file.getvalue())}")
    
    # Set document type in session state
    st.session_state.current_document_type = document_type
    
    # Mark as processed in session state based on document type
    if document_type == "driver_license":
        st.session_state.driver_license_processed = True
        st.session_state.uploaded_driver_license = file
        auto_message = "I've uploaded my driving license"
    elif document_type == "vehicle_inspection":
        st.session_state.vehicle_inspection_processed = True
        st.session_state.uploaded_vehicle_inspection = file
        auto_message = "I've uploaded my vehicle inspection certificate"
    elif document_type == "insurance":
        st.session_state.insurance_processed = True
        st.session_state.uploaded_insurance = file
        auto_message = "I've uploaded my automobile liability insurance"
    
    # Convert file to bytes for processing
    img_bytes = file.getvalue()
    img_file = io.BytesIO(img_bytes)
    img_file.name = file.name
    
    # Show success message
    st.success(f"✅ {document_type.replace('_', ' ').title()} uploaded successfully! Processing...")
    
    # Record user message in chat
    user_msg = {"role": "user", "content": auto_message}
    st.session_state.displayed_messages.append(user_msg)
    
    # Show user message in chat
    with st.chat_message("user"):
        st.write(auto_message)
    
    # Process document with OCR
    with st.spinner(f"Processing your {document_type.replace('_', ' ')}..."):
        try:
            logger.info(f"Starting OCR processing for {document_type}")
            # Process with chat_with_bot
            full_history, display_messages = chat_with_bot(
                auto_message, 
                st.session_state.messages,
                img_file
            )
            
            # Update conversation history
            st.session_state.messages = full_history
            logger.info(f"OCR processing complete, received {len(display_messages)} display messages")
            
            # Display assistant response
            if display_messages:
                for msg in display_messages:
                    if msg["role"] == "assistant":
                        with st.chat_message("assistant"):
                            st.write(msg["content"])
                        # Add to displayed messages
                        st.session_state.displayed_messages.append(msg)
            else:
                logger.warning(f"No display messages returned from processing {document_type}")
                st.warning("Processing complete, but no results were returned. Please try again or contact support.")
        except Exception as e:
            logger.error(f"Error processing {document_type}: {str(e)}", exc_info=True)
            st.error(f"Error processing your document: {str(e)}")
    
    # Force a rerun to update the UI
    st.rerun()

# Initialize session states
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_driver_license" not in st.session_state:
    st.session_state.uploaded_driver_license = None
if "uploaded_vehicle_inspection" not in st.session_state:
    st.session_state.uploaded_vehicle_inspection = None
if "uploaded_insurance" not in st.session_state:
    st.session_state.uploaded_insurance = None
if "driver_license_processed" not in st.session_state:
    st.session_state.driver_license_processed = False
if "vehicle_inspection_processed" not in st.session_state:
    st.session_state.vehicle_inspection_processed = False
if "insurance_processed" not in st.session_state:
    st.session_state.insurance_processed = False
if "current_document_type" not in st.session_state:
    st.session_state.current_document_type = None
if "displayed_messages" not in st.session_state:
    st.session_state.displayed_messages = []
if "report_generated" not in st.session_state:
    st.session_state.report_generated = False
if "report_content" not in st.session_state:
    st.session_state.report_content = ""
if "show_report" not in st.session_state:
    st.session_state.show_report = False
# Add new session states for agent selection screen
if "settings_configured" not in st.session_state:
    st.session_state.settings_configured = False
if "selected_agents" not in st.session_state:
    st.session_state.selected_agents = []
if "processing_file" not in st.session_state:
    st.session_state.processing_file = False
if "last_upload_time" not in st.session_state:
    st.session_state.last_upload_time = 0

# Function to convert LangChain messages to dictionaries if needed
def convert_message(msg):
    if isinstance(msg, dict) and "role" in msg and "content" in msg:
        return msg
    if hasattr(msg, 'type'):
        if msg.type == "human":
            return {"role": "user", "content": msg.content}
        else:
            return {"role": "assistant", "content": msg.content}
    if hasattr(msg, '__class__') and hasattr(msg, 'content'):
        # Handle LangChain message classes
        if 'human' in msg.__class__.__name__.lower():
            return {"role": "user", "content": msg.content}
        elif 'ai' in msg.__class__.__name__.lower():
            return {"role": "assistant", "content": msg.content}
    return {"role": "assistant", "content": str(msg)}

# Function to generate report using the report agent
def generate_comprehensive_report():
    with st.spinner("Generating comprehensive report..."):
        try:
            # Check if report_agent is enabled
            if "report_agent" not in st.session_state.selected_agents:
                st.warning("Report Agent is not enabled in your current settings. Please enable it in the settings to generate reports.")
                return None
            
            # Direct import for direct access to report agent
            from app1 import report_agent, generate_report
            
            # Create a report request
            report_request = {"role": "user", "content": "Please generate a comprehensive report of all my information"}
            
            # Call the report generation function directly
            st.info("Generating report... This may take a moment.")
            
            # Direct use of the generate_report function from app1.py
            try:
                # First attempt: Use the raw function to generate report
                report_content = generate_report(st.session_state.messages)
                st.success("Report generated successfully!")
            except Exception as e1:
                st.warning(f"First method failed, trying alternative approach: {str(e1)}")
                try:
                    # Second attempt: Use the graph node directly
                    result = report_agent.invoke({"messages": st.session_state.messages + [report_request]})
                    
                    # Find the last assistant message in the result
                    report_content = None
                    if "messages" in result:
                        for msg in reversed(result["messages"]):
                            if hasattr(msg, "role") and msg.role == "assistant" and hasattr(msg, "content"):
                                report_content = msg.content
                                break
                            elif isinstance(msg, dict) and msg.get("role") == "assistant" and "content" in msg:
                                report_content = msg["content"]
                                break
                    
                    if not report_content:
                        st.error("Couldn't extract report content from result")
                        return None
                    
                    st.success("Report generated successfully via alternative method!")
                except Exception as e2:
                    st.error(f"Both methods failed: {str(e2)}")
                    return None
            
            # Store the report in session state
            st.session_state.report_content = report_content
            st.session_state.report_generated = True
            st.session_state.show_report = True
            
            # Return the generated report content
            return report_content
        except Exception as e:
            st.error(f"Error generating report: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return None

# Check if settings have been configured
if not st.session_state.settings_configured:
    # Display agent selection screen
    st.title("🚗 Transportation Assistant Settings")
    st.write("Welcome! Please configure your transportation assistant.")
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Agent Configuration")
        
        # Mandatory agents with checkboxes - disabled and pre-checked
        st.write("**Mandatory Agents:**")
        st.checkbox("SQL Agent", value=True, disabled=True,
                   help="Retrieves your commuting details from the database")
        st.checkbox("Verification Agent", value=True, disabled=True,
                   help="Verifies your document details against your profile")
        st.checkbox("Compliance Agent", value=True, disabled=True,
                   help="Calculates transportation allowance based on your commuting data")
        st.checkbox("Report Agent", value=True, disabled=True,
                   help="Generates comprehensive reports of your information")
        
        # Optional agents with individual checkboxes for better control
        st.write("**Optional OCR Agents:**")
        
        # Use individual checkboxes for better visual separation
        driver_license_enabled = st.checkbox(
            "Driver License OCR Agent", 
            value=True,
            help="Processes your driving license using Azure OCR technology"
        )
        
        vehicle_inspection_enabled = st.checkbox(
            "Vehicle Inspection OCR Agent", 
            value=False,
            help="Processes your vehicle inspection certificate"
        )
        
        insurance_enabled = st.checkbox(
            "Insurance OCR Agent", 
            value=False,
            help="Processes your automobile liability insurance certificate"
        )
        
        # Field selection for each selected agent (only shown if the agent is enabled)
        if driver_license_enabled:
            st.write("**Driver License Fields:**")
            license_fields = st.multiselect(
                "Select driver license fields to extract:",
                ["Full Name", "License Number", "Issue Date", "Expiry Date", "Address"],
                default=["Full Name", "License Number", "Expiry Date"],
                help="Only these selected fields will be extracted and displayed"
            )
            
        if vehicle_inspection_enabled:
            st.write("**Vehicle Inspection Fields:**")
            vehicle_fields = st.multiselect(
                "Select vehicle inspection fields to extract:",
                ["License Plate Number", "Owner's Name", "User Name", "Vehicle Model", 
                 "Vehicle Identification Number", "Registration Date", "Vehicle Inspection Expiration Date", 
                 "Engine Displacement", "Vehicle Type", "Vehicle Weight", "Owner's Address"],
                default=["License Plate Number", "Owner's Name", "Vehicle Model", "Vehicle Inspection Expiration Date"],
                help="Only these selected fields will be extracted and displayed"
            )
            
        if insurance_enabled:
            st.write("**Insurance Fields:**")
            insurance_fields = st.multiselect(
                "Select insurance fields to extract:",
                ["Insurance Company Name", "Insurance Certificate Number", "License Plate Number", 
                 "Insurance Period", "Policyholder Name"],
                default=["Insurance Company Name", "Insurance Certificate Number", "Insurance Period"],
                help="Only these selected fields will be extracted and displayed"
            )
        
        if st.button("Save Settings", type="primary"):
            # Collect the selected agents - mandatory first
            selected_agents = ["sql_agent", "verification_agent", "compliance_agent", "report_agent"]
            
            # Add optional OCR agents if selected
            if driver_license_enabled:
                selected_agents.append("ocr_driver_license")
                st.session_state.license_fields = license_fields
                print(f"SETTINGS SAVED - License fields selected: {license_fields}")
            
            if vehicle_inspection_enabled:
                selected_agents.append("ocr_vehicle_inspection") 
                st.session_state.vehicle_fields = vehicle_fields
                print(f"SETTINGS SAVED - Vehicle inspection fields selected: {vehicle_fields}")
            
            if insurance_enabled:
                selected_agents.append("ocr_insurance")
                st.session_state.insurance_fields = insurance_fields
                print(f"SETTINGS SAVED - Insurance fields selected: {insurance_fields}")
            
            # Log all selected fields to help with debugging
            logger = logging.getLogger("streamlit_app")
            logger.setLevel(logging.INFO)
            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
                logger.addHandler(handler)
            
            logger.info("===================== SETTINGS SAVED =====================")
            logger.info(f"Selected agents: {selected_agents}")
            if driver_license_enabled:
                logger.info(f"Selected license fields: {license_fields}")
            if vehicle_inspection_enabled:
                logger.info(f"Selected vehicle fields: {vehicle_fields}")
            if insurance_enabled:
                logger.info(f"Selected insurance fields: {insurance_fields}")
            logger.info("=========================================================")
            
            # Update the session state
            st.session_state.selected_agents = selected_agents
            st.session_state.settings_configured = True
            
            # Update the workflow with selected agents
            update_workflow(selected_agents)
            
            st.success("Settings saved successfully! Starting your transportation assistant...")
            st.rerun()
    
    with col2:
        st.subheader("Agent Descriptions")
        st.markdown("""
        **Mandatory Agents:**
        
        **SQL Agent**  
        Queries the database to retrieve your commuting details including mode of transport, 
        address, and distance information.
        
        **Verification Agent**  
        Verifies that your documents are valid by checking details like 
        expiry dates and matching names with your profile.
        
        **Compliance Agent**  
        Calculates your transportation allowance based on the distance 
        and number of days you traveled.
        
        **Report Agent**  
        Generates a comprehensive report summarizing all your transportation 
        and document information.
        
        **Optional OCR Agents:**
        
        **Driver License OCR Agent**  
        Processes your driving license using Azure OCR technology to extract 
        details like name, license number, and expiry date.
        
        **Vehicle Inspection OCR Agent**  
        Processes your vehicle inspection certificate to extract details like
        license plate number, vehicle model, registration dates, and more.
        
        **Insurance OCR Agent**  
        Processes your automobile liability insurance certificate to extract 
        details like insurance company, policy number, and coverage period.
        """)
        
        st.info("You can select which fields to extract for each OCR agent. Only the selected fields will be processed, displayed in responses, and included in reports.")
        
        st.warning("Important: If you deselect fields that are needed for verification (such as 'Full Name' or 'Expiry Date'), the verification process may be limited.")
        
        # Add a more detailed explanation of the field selection impact
        st.expander("How Field Selection Affects Functionality").markdown("""
        Your field selections impact different aspects of the system:
        
        - **OCR Processing**: Only selected fields will be extracted from your documents
        - **Verification**: For driver licenses, 'Full Name' is needed to verify name matches, and 'Expiry Date' to verify license validity
        - **Reports**: Only selected fields will appear in generated reports
        - **Chat Responses**: Responses will only mention the selected fields
        
        For example, if you deselect 'Full Name' from the driver license fields, the system won't be able to verify if the name on the license matches your identity.
        """)
else:
    # Set up the sidebar for license upload and report generation
    with st.sidebar:
        st.title("🚗 Transportation Assistant")
        
        # Show currently enabled agents in sidebar
        st.subheader("Enabled Agents")
        for agent in st.session_state.selected_agents:
            st.write(f"✅ {agent.replace('_', ' ').title()}")
        
        # Add button to reconfigure settings
        if st.button("Change Agent Settings"):
            st.session_state.settings_configured = False
            st.rerun()
        
        # Document Upload section with tabs for different document types
        st.header("📄 Document Upload")
        tab1, tab2, tab3 = st.tabs(["Driving License", "Vehicle Inspection", "Insurance"])
        
        with tab1:
            # Driver License Upload
            st.subheader("Driving License")
            
            # Check if OCR agent is enabled
            if "ocr_driver_license" not in st.session_state.selected_agents:
                st.warning("Driver License OCR Agent is not enabled in your current settings. Your license won't be processed.")
                # Show disabled uploader for UI consistency but with a message
                st.file_uploader("Upload disabled", type=['png', 'jpg', 'jpeg'], disabled=True, key="dl_disabled")
            else:
                st.write("Upload your driving license")
                
                # Simple direct file uploader with a fixed key
                uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg'], key="driver_license_uploader", 
                                                 help="Upload your driver license image here")
                
                # Add a process button to ensure explicit processing
                if uploaded_file:
                    logger.info(f"Driver license file detected: {uploaded_file.name}")
                    if st.button("Process Driver License", type="primary"):
                        # Process the file immediately upon button click
                        logger.info(f"Processing driver license file: {uploaded_file.name}")
                        handle_upload(uploaded_file, "driver_license")
                        
                # Add a button to allow new upload
                if st.session_state.driver_license_processed:
                    if st.button("Upload a different license", key="reset_license_btn"):
                        st.session_state.driver_license_processed = False
                        st.session_state.uploaded_driver_license = None
                        # Reset the file uploader by forcing a rerun
                        st.rerun()
        
        with tab2:
            # Vehicle Inspection Upload
            st.subheader("Vehicle Inspection")
            
            # Check if OCR agent is enabled
            if "ocr_vehicle_inspection" not in st.session_state.selected_agents:
                st.warning("Vehicle Inspection OCR Agent is not enabled in your current settings. Your certificate won't be processed.")
                # Show disabled uploader for UI consistency but with a message
                st.file_uploader("Upload disabled", type=['png', 'jpg', 'jpeg'], disabled=True, key="vi_disabled")
            else:
                st.write("Upload your vehicle inspection certificate")
                
                # Simple direct file uploader with a fixed key
                uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg'], key="vehicle_inspection_uploader",
                                                help="Upload your vehicle inspection certificate here")
                
                # Add a process button to ensure explicit processing
                if uploaded_file:
                    logger.info(f"Vehicle inspection file detected: {uploaded_file.name}")
                    if st.button("Process Vehicle Inspection", type="primary"):
                        # Process the file immediately upon button click
                        logger.info(f"Processing vehicle inspection file: {uploaded_file.name}")
                        handle_upload(uploaded_file, "vehicle_inspection")
                        
                # Add a button to allow new upload
                if st.session_state.vehicle_inspection_processed:
                    if st.button("Upload a different certificate", key="reset_inspection_btn"):
                        st.session_state.vehicle_inspection_processed = False
                        st.session_state.uploaded_vehicle_inspection = None
                        # Reset the file uploader by forcing a rerun
                        st.rerun()
        
        with tab3:
            # Insurance Upload
            st.subheader("Automobile Insurance")
            
            # Check if OCR agent is enabled
            if "ocr_insurance" not in st.session_state.selected_agents:
                st.warning("Insurance OCR Agent is not enabled in your current settings. Your insurance document won't be processed.")
                # Show disabled uploader for UI consistency but with a message
                st.file_uploader("Upload disabled", type=['png', 'jpg', 'jpeg'], disabled=True, key="ins_disabled")
            else:
                st.write("Upload your automobile liability insurance")
                
                # Simple direct file uploader with a fixed key
                uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg'], key="insurance_uploader",
                                                help="Upload your insurance document here")
                
                # Add a process button to ensure explicit processing
                if uploaded_file:
                    logger.info(f"Insurance file detected: {uploaded_file.name}")
                    if st.button("Process Insurance Document", type="primary"):
                        # Process the file immediately upon button click
                        logger.info(f"Processing insurance file: {uploaded_file.name}")
                        handle_upload(uploaded_file, "insurance")
                        
                # Add a button to allow new upload
                if st.session_state.insurance_processed:
                    if st.button("Upload a different insurance document", key="reset_insurance_btn"):
                        st.session_state.insurance_processed = False
                        st.session_state.uploaded_insurance = None
                        # Reset the file uploader by forcing a rerun
                        st.rerun()

    # Main content area with chat interface
    st.subheader("💬 Conversation")

    # Clear chat button to help with testing and reset
    col1, col2 = st.columns([5, 1])
    with col2:
        if st.button("🗑️ Clear Chat", help="Clear the conversation history"):
            st.session_state.messages = []
            st.session_state.displayed_messages = []
            st.rerun()

    # Chat container - scrollable area with messages
    chat_container = st.container()
    with chat_container:
        # Display messages from the tracked displayed_messages list to avoid duplicates
        for message in st.session_state.displayed_messages:
            msg = convert_message(message)
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    # Input area at the bottom - fixed position
    prompt = st.chat_input("What would you like to know about your commuting details?")

    if prompt:
        # Only add to displayed messages if it's not already there
        message_exists = False
        for msg in st.session_state.displayed_messages:
            if msg.get("role") == "user" and msg.get("content") == prompt:
                message_exists = True
                break
            
        if not message_exists:
            user_msg = {"role": "user", "content": prompt}
            st.session_state.displayed_messages.append(user_msg)
            
            # Display user message
            with st.chat_message("user"):
                st.write(prompt)
        
        # Get the image file if available based on current document type
        img_file = None
        if st.session_state.current_document_type == "driver_license" and st.session_state.uploaded_driver_license:
            uploaded_file = st.session_state.uploaded_driver_license
            img_bytes = uploaded_file.getvalue()
            img_file = io.BytesIO(img_bytes)
            img_file.name = uploaded_file.name
        elif st.session_state.current_document_type == "vehicle_inspection" and st.session_state.uploaded_vehicle_inspection:
            uploaded_file = st.session_state.uploaded_vehicle_inspection
            img_bytes = uploaded_file.getvalue()
            img_file = io.BytesIO(img_bytes)
            img_file.name = uploaded_file.name
        elif st.session_state.current_document_type == "insurance" and st.session_state.uploaded_insurance:
            uploaded_file = st.session_state.uploaded_insurance
            img_bytes = uploaded_file.getvalue()
            img_file = io.BytesIO(img_bytes)
            img_file.name = uploaded_file.name
        
        # Process the message with the chatbot
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    full_history, display_messages = chat_with_bot(
                        prompt, 
                        st.session_state.messages,
                        img_file
                    )
                    
                    # Update backend conversation history
                    st.session_state.messages = full_history
                    
                    # Display all assistant messages
                    if display_messages:
                        # Always show at least one message
                        response_shown = False
                        for msg in display_messages:
                            if msg["role"] == "assistant":
                                st.write(msg["content"])
                                response_shown = True
                                # Add to displayed messages
                                st.session_state.displayed_messages.append(msg)
                        
                        # If no messages were shown, get the last message from full history as a fallback
                        if not response_shown:
                            for msg in reversed(full_history):
                                if hasattr(msg, "role") and msg.role == "assistant":
                                    content = msg.content
                                    st.write(content)
                                    st.session_state.displayed_messages.append({"role": "assistant", "content": content})
                                    break
                                elif isinstance(msg, dict) and msg.get("role") == "assistant":
                                    content = msg.get("content", "")
                                    st.write(content)
                                    st.session_state.displayed_messages.append({"role": "assistant", "content": content})
                                    break
                    else:
                        # Fallback: display the last assistant message from full history
                        for msg in reversed(full_history):
                            if hasattr(msg, "role") and msg.role == "assistant":
                                content = msg.content
                                st.write(content)
                                st.session_state.displayed_messages.append({"role": "assistant", "content": content})
                                break
                            elif isinstance(msg, dict) and msg.get("role") == "assistant":
                                content = msg.get("content", "")
                                st.write(content)
                                st.session_state.displayed_messages.append({"role": "assistant", "content": content})
                                break
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())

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
        if "human" in message.__class__.__name__.lower():
            return {"role": "user", "content": message.content}
        elif "ai" in message.__class__.__name__.lower():
            return {"role": "assistant", "content": format_assistant_content(message.content)}
    elif isinstance(message, dict):
        # Dictionary message object
        if message.get("role") == "user":
            return {"role": "user", "content": message.get("content", "")}
        elif message.get("role") == "assistant":
            return {"role": "assistant", "content": format_assistant_content(message.get("content", ""))}
    
    # If we can't determine the type but it has content, return it as assistant message
    if hasattr(message, "content") and message.content:
        return {"role": "assistant", "content": format_assistant_content(message.content)}
    
    return None

def format_assistant_content(content):
    """Format assistant content for better display."""
    if not content:
        return ""
        
    # Enhance the display of specific information types
    if "• User:" in content or "commuting details" in content.lower():
        # Format commuting details in a highlighted way
        content = f"Here are your commuting details:\n\n{content}"
        
    if "License Number:" in content and "Name:" in content:
        # Format license details in a structured way
        content = f"I've extracted your license details:\n\n{content}"
        
    if "✅ License verification" in content:
        # Format successful verification prominently
        content = f"**VERIFICATION RESULT**\n{content}"
        
    if "⚠️" in content:
        # Format warning messages prominently
        content = f"**ATTENTION REQUIRED**\n{content}"
        
    # Check if this is a report (contains report-specific headings)
    report_indicators = ["Transportation Service Report", "Transportation Report", "# User Information", "# Commuting Details"]
    if any(indicator in content for indicator in report_indicators):
        # Add special formatting for reports
        content = f"**TRANSPORTATION REPORT**\n\n{content}"
        
    return content 