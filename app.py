import streamlit as st
# Must be the first Streamlit command
st.set_page_config(page_title="Species Details Analyzer")

# Set up custom CSS for Bangla font
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Bengali:wght@400;700&display=swap');
        .bangla-text {
            font-family: 'Noto Sans Bengali', sans-serif;
            font-size: 14px;
            line-height: 1.4;
            max-height: 60vh;
            overflow-y: auto;
        }
        .english-text {
            max-height: 60vh;
            overflow-y: auto;
            font-size: 14px;
            line-height: 1.4;
        }
    </style>
""", unsafe_allow_html=True)

from PIL import Image
import io
import base64
import os
from groq import Groq
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize session state for tracking changes
if 'last_upload_id' not in st.session_state:
    st.session_state.last_upload_id = None

# Initialize Groq client with proper error handling
api_key = os.getenv('GROQ_API_KEY')
if not api_key:
    st.error("GROQ_API_KEY not found in environment variables. Please check your .env file.")
    st.stop()

try:
    os.environ["GROQ_API_KEY"] = api_key
    client = Groq()
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {str(e)}")
    st.error(f"Error initializing the API client: {str(e)}")
    st.stop()

def encode_image_to_base64(image):
    try:
        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            image = image.convert('RGB')
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Save image to buffer
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG", quality=95)
        return base64.b64encode(buffered.getvalue()).decode()
    except Exception as e:
        logger.error(f"Error encoding image: {str(e)}")
        raise

def get_english_description(image):
    try:
        base64_image = encode_image_to_base64(image)
        chat_completion = client.chat.completions.create(
            model="mixtral-8x7b-32768",
            messages=[
                {
                    "role": "system",
                    "content": """You are an expert botanist and biologist. Analyze images and provide accurate, detailed descriptions with scientific precision.
                    Instructions:
                    1. Provide complete information for all 3 points
                    2. Format the response exactly as requested
                    3. Do not skip any sections"""
                },
                {
                    "role": "user",
                    "content": f"""Analyze this image and provide a detailed description with exactly these 3 points:

1. Scientific Information:
   - Scientific name
   - Common names
   - Family classification
   - Origin/native region

2. Physical Description:
   - Size and shape
   - Colors and patterns
   - Distinctive features
   - Overall appearance

3. Uses and Significance:
   - Traditional/medicinal uses
   - Cultural importance
   - Economic value
   - Conservation status

Instructions:
1. Provide specific, accurate information based on what you can observe in the image
2. Include all points in each section
3. Format the response exactly as shown above with correct numbering (1, 2, 3)
4. Do not skip any sections"""
                }
            ],
            temperature=0.5,
            max_tokens=2000,
            stream=False
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        logger.error(f"Error generating English description: {str(e)}")
        return f"Error generating English description: {str(e)}"

def get_bangla_description(image):
    try:
        base64_image = encode_image_to_base64(image)
        chat_completion = client.chat.completions.create(
            model="mixtral-8x7b-32768",
            messages=[
                {
                    "role": "system",
                    "content": """আপনি একজন বিশেষজ্ঞ উদ্ভিদবিদ এবং জীববিজ্ঞানী। ছবি বিশ্লেষণ করে বৈজ্ঞানিক নির্ভুলতার সাথে বিস্তারিত বর্ণনা প্রদান করুন। 
                    নির্দেশনা:
                    ১. সব ৩টি পয়েন্টের জন্য সম্পূর্ণ তথ্য দিন
                    ২. নির্দিষ্ট ফরম্যাট অনুযায়ী উত্তর দিন
                    ৩. কোন বিভাগ বাদ দিবেন না এবং ক্রমিক নম্বর সঠিক রাখুন
                    ৪. সব তথ্য শুধুমাত্র বাংলায় দিন
                    ৫. ইংরেজি ব্যবহার করবেন না"""
                },
                {
                    "role": "user",
                    "content": f"""এই ছবিটি বিশ্লেষণ করে নিম্নলিখিত ৩টি বিষয়ে বিস্তারিত বর্ণনা প্রদান করুন:

১. বৈজ্ঞানিক তথ্য:
   - বৈজ্ঞানিক নাম
   - সাধারণ নাম
   - পরিবার শ্রেণী
   - উৎপত্তি/দেশীয় অঞ্চল

২. বাহ্যিক বর্ণনা:
   - আকার ও আকৃতি
   - রং এবং নকশা
   - বৈশিষ্ট্যপূর্ণ বৈশিষ্ট্য
   - সামগ্রিক চেহারা

৩. ব্যবহার এবং গুরুত্ব:
   - ঐতিহ্যগত/ঔষধি ব্যবহার
   - সাংস্কৃতিক গুরুত্ব
   - অর্থনৈতিক মূল্য
   - সংরক্ষণ অবস্থা

নির্দেশনা:
১. অনুগ্রহ করে ছবিতে যা দেখতে পাচ্ছেন তার উপর ভিত্তি করে নির্দিষ্ট, সঠিক তথ্য প্রদান করুন
২. প্রতিটি বিভাগের সব পয়েন্ট অন্তর্ভুক্ত করুন
৩. উপরের ফরম্যাট অনুযায়ী উত্তর দিন এবং ক্রমিক নম্বর (১, ২, ৩) সঠিক রাখুন
৪. কোন বিভাগ বাদ দিবেন না
৫. সব তথ্য শুধুমাত্র বাংলায় দিন
৬. ইংরেজি ব্যবহার করবেন না"""
                }
            ],
            temperature=0.5,
            max_tokens=2000,
            stream=False
        )
        bangla_text = chat_completion.choices[0].message.content
        return f'<div class="bangla-text">{bangla_text}</div>'
    except Exception as e:
        logger.error(f"Error generating Bangla description: {str(e)}")
        return f'<div class="bangla-text">বর্ণনা তৈরিতে ত্রুটি: {str(e)}</div>'

def main():
    st.title("Get The Details About This Picture")
    
    uploaded_file = st.file_uploader("Selector To Browse the Image From PC", 
                                   type=['png', 'jpg', 'jpeg'],
                                   key='image_uploader')
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.header("English Description")
                with st.spinner('Generating English description...'):
                    english_description = get_english_description(image)
                    st.markdown(f'<div class="english-text">{english_description}</div>', unsafe_allow_html=True)
                
            with col2:
                st.header("বাংলা বর্ণনা")
                with st.spinner('বাংলা বর্ণনা তৈরি হচ্ছে...'):
                    bangla_description = get_bangla_description(image)
                    st.markdown(bangla_description, unsafe_allow_html=True)
                    
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            st.error(f"Error processing image: {str(e)}")

if __name__ == "__main__":
    main()
