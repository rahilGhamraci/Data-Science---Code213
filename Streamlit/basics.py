# Importing the libraries
import streamlit as st
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import seaborn as sns
import requests



# Example of defining a page function
def home_page():
    # Set a title for the page
    st.title("🏠 Home Page")

    # Write the content of the page
    st.write("Welcome to the **Streamlit Tutorial**! 👋")
    st.write("""
    This mini-project is designed to help you learn the **basics of Streamlit** 
    and explore its **main components**.  
    Streamlit is an excellent tool for building interactive web apps, 
    especially for deploying **machine learning** and **deep learning** models.

    In this tutorial, we’ll explore how to:
    - Display text, images, and data  
    - Create input widgets (buttons, sliders, text boxes, etc.)  
    - Organize your app with pages and sidebars  

    Let’s dive in and discover the power of Streamlit together! 🚀
    """)

    # Display a smaller image
    image = Image.open("Images/logo.png")
    st.image(image, width=250)  



# for the file uploader



# This page presents the different input fields we can use in a Streamlit app
def inputs_page(): 

    st.title("🧾 Input Fields Demo")

    st.write("""
    In this section, we explore various **Streamlit input widgets** 
    that allow users to interact with your application.
    """)

    st.divider()

    # Text Input
    st.subheader("1 Text Input")
    name = st.text_input("Enter your name:", "")
    st.write(f"Your name is: **{name}**")

    # Password Input
    st.subheader("2 Password Input")
    password = st.text_input("Enter your password:", 
                             type="password")
    st.write("_(Displayed here for demo purposes — never show real passwords in production apps!)_")

    st.divider()

    # Text Area
    st.subheader("3 Text Area")

    user_input = st.text_area("✍️ Write your text here...")

    if st.button("Analyze Text"):
        if user_input.strip():  # ensure it's not empty
            st.success(f"You wrote:\n\n{user_input}")
            # traitement ici
        else:
            st.warning("Please enter some text before analyzing.")


    st.divider()

    # File Uploader
    st.subheader("4 File Uploader")
    uploaded_file = st.file_uploader("📂 Upload your text file", type="txt")       
    if uploaded_file is not None:
        lines = uploaded_file.read().decode("utf-8").splitlines()
        cleaned_lines = [line.strip() for line in lines if line.strip()]
        st.write("✅ File successfully uploaded and cleaned:")
        st.write(cleaned_lines)

    st.divider()

    # Selectbox
    st.subheader("5 Select Box (Dropdown Menu)")
    user_gender = st.selectbox("Choose your gender:", ["Select...", "Male", "Female"])  
    
    if user_gender == "Male":
        st.info("👋 Hello Sir, welcome to our Streamlit tutorial!")
    elif user_gender == "Female":
        st.info("👋 Hello Madam, welcome to our Streamlit tutorial!")
    else:
        st.warning("Please select your gender above to continue.")

    st.divider()

    # 🔹 Working with CSV Files
    st.subheader("6 Display a CSV File")
    try:
        df = pd.read_csv("Data/data.csv", sep=';')
        st.dataframe(df)

    except FileNotFoundError:
        st.error("❌ The file 'Data/data.csv' was not found. Please make sure it exists in the Data folder.")


st.markdown("""
    <style>
    .stPlotlyChart{
                background-color: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                margin: 10px 3px;
                text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)



def data_visualization_page():
    
    df = pd.read_csv("Data/data.csv", sep=';')

    st.session_state.df = df
    
    # ---------------------- Title ----------------------
    st.markdown("""
        <div style="text-align: center; color: #2c3e50; font-weight: bold; font-size: 24px; margin-bottom: 30px;">
            🎓 Students Distribution Overview
        </div>
    """, unsafe_allow_html=True)

    selected_course = st.selectbox("🎓 Select Course", options=sorted(
        df['Course'].unique()))
    filtered_df = df[df['Course'] == selected_course]

    # ---------------------- Gender vs Target ----------------------
    col1, col2 = st.columns(2)


    with col1:
        target_counts_per_gender = filtered_df.groupby(['Gender','Target']).size().reset_index(name='count')
        
        fig1 = px.bar(
            target_counts_per_gender,
            x="Gender",
            y="count",
            color="Target",
            labels={"count": "Number of Students", "Gender": "Gender"},
            title="Gender vs Academic Outcome"
        )
        fig1.update_layout(
            xaxis_tickangle=-30,
            plot_bgcolor="white",
            paper_bgcolor="white",
            bargap=0.2,
            font=dict(color="black"),
        )
        st.plotly_chart(fig1, use_container_width=True)

    # ---------------------- Scholarship vs Target ----------------------
    with col2:
        target_counts_per_scholar = filtered_df.groupby(['Scholarship holder','Target']).size().reset_index(name='count')
        
        fig2 = px.bar(
            target_counts_per_scholar,
            x="Scholarship holder",
            y="count",
            color="Target",
            labels={"count": "Number of Students", "Scholarship holder": "Scholarship Holder"},
            title="Scholarship Status vs Academic Outcome"
        )
        fig2.update_layout(
            xaxis_tickangle=-30,
            plot_bgcolor="white",
            paper_bgcolor="white",
            bargap=0.2,
            font=dict(color="black"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ---------------------- Heatmap: Daytime/Evening Attendance ----------------------
    st.markdown("""
        <div style="text-align: center; color: #2c3e50; font-weight: bold; font-size: 22px; margin-top: 40px;">
              Distribution by Study Period and Academic Outcome
        </div>
    """, unsafe_allow_html=True)

    heatmap_data = df.groupby(['Daytime/evening attendance\t', 'Target']).size().unstack(fill_value=0)

    fig3 = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale='Spectral',
            colorbar=dict(title='Number of Students')
        )
    )
    fig3.update_layout(
        yaxis_title="Daytime/Evening Attendance",
        xaxis_title="Target",
        font=dict(size=14),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=600,    
        height=500, 
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ---------------------- Sunburst Chart ----------------------
    st.markdown("""
        <div style="text-align: center; color: #2c3e50; font-weight: bold; font-size: 22px; margin-top: 50px;">
            📘 Distribution of Students by Course and Academic Outcome
        </div>
    """, unsafe_allow_html=True)

    sunburst_data = df.groupby(['Course', 'Target']).size().reset_index(name='count')
    
    fig4 = px.sunburst(
        sunburst_data,
        path=['Course', 'Target'],
        values='count',
        color='Target',
        color_discrete_sequence=px.colors.qualitative.Set3,
    )
    st.plotly_chart(fig4, use_container_width=True)

    #------------------------------

    fig5 = px.pie(df, names='Target', title='Overall Distribution of Academic Outcomes')
    st.plotly_chart(fig5, use_container_width=True)

    # -----------------------------

    fig6 = px.box(df, x='Target', y='Age at enrollment', title='Age Distribution by Outcome')
    st.plotly_chart(fig6, use_container_width=True)

    # ---------------------- Scatter Plot --------------------------------------------
    
    st.markdown("""
        <div style="text-align: center; color: black; font-weight: bold; margin-top: 40px;">
            <strong>📊 Scatter Plot: Explore Relationships Between Two Variables</strong>
        </div>
    """, unsafe_allow_html=True)

    # Get list of numerical columns (exclude Target which is object)
    numerical_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Let the user select x and y axes
    col1, col2 = st.columns(2)
    with col1:
        x_axis = st.selectbox("Select X-axis variable:", numerical_columns, 
                              index=numerical_columns.
                              index("Admission grade") if "Admission grade" 
                              in numerical_columns else 0)
    with col2:
        y_axis = st.selectbox("Select Y-axis variable:", numerical_columns,
                               index=numerical_columns.
                               index("Curricular units 1st sem (grade)") 
                               if "Curricular units 1st sem (grade)" 
                               in numerical_columns else 1)

    # Create scatter plot
    fig7 = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        color='Target',
        title=f"Scatter Plot of {x_axis} vs {y_axis}",
        labels={x_axis: x_axis, y_axis: y_axis},
        color_discrete_sequence=px.colors.qualitative.Set1
    )

    fig7.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="black"),
        width=800,
        height=500
    )

    st.plotly_chart(fig7, use_container_width=True)

    #----------------
    corr = df.corr(numeric_only=True)
    
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                         title="Correlation Heatmap")
    
    st.plotly_chart(fig_corr, use_container_width=True)

    #-----------
    column = st.selectbox("Select variable for histogram:", numerical_columns)

    fig_hist = px.histogram(df, x=column, color='Target', barmode='overlay', 
                            nbins=30, title=f"Distribution of {column}")
    
    st.plotly_chart(fig_hist, use_container_width=True)


def description(df):
    """
    Generate a DataFrame containing a description of the input DataFrame.
    """
    colonnes_description = []

    for col in df.columns:
        colonnes_description.append([
            col,  
            df[col].count(), 
            str(df[col].dtype)  
        ])

    desc_df = pd.DataFrame(colonnes_description, columns=["Name", "Values not null", "Type"])
    return desc_df

#---------------------

def data_description_page():
    st.title("📘 Data Description and Exploration")

    # Load data once
    if "df" not in st.session_state:
        st.session_state.df = pd.read_csv("Data/data.csv", sep=';')

    df = st.session_state.df

    # --- General Data Overview ---
    st.subheader("General Information")
    st.dataframe(description(df), use_container_width=True)

    # --- Dataset Shape and Missing Values ---
    st.markdown("### Dataset Overview")
    st.write(f"**Number of Rows:** {df.shape[0]}")
    st.write(f"**Number of Columns:** {df.shape[1]}")
    st.write(f"**Missing Values (total):** {df.isna().sum().sum()}")

    # --- User selects a column to explore ---
    st.markdown("### 📊 Explore a Specific Attribute")
    selected_col = st.selectbox("Select a column to view details:", df.columns)

    # --- Compute stats for the selected column ---
    col_data = df[selected_col]
    st.markdown(f"####  Details for `{selected_col}`")

    # General info
    st.write(f"**Data Type:** {col_data.dtype}")
    st.write(f"**Non-null count:** {col_data.count()} / {len(df)}")
    st.write(f"**Missing values:** {col_data.isna().sum()}")

    # If numeric column : show stats
    if pd.api.types.is_numeric_dtype(col_data):
        st.write(f"**Mean:** {col_data.mean():.2f}")
        st.write(f"**Standard Deviation:** {col_data.std():.2f}")
        st.write(f"**Minimum:** {col_data.min()}")
        st.write(f"**Maximum:** {col_data.max()}")
        st.write(f"**Median:** {col_data.median()}")

        # Small histogram for distribution
        st.bar_chart(col_data)
    
    # If categorical column : show unique values
    else:
        st.write(f"**Number of unique values:** {col_data.nunique()}")
        st.write("**Most frequent values:**")
        st.dataframe(col_data.value_counts().head(10))
    

        
def handle_outliers(df, columns, strategy='mean', iqr_multiplier=1.5):
    df_cleaned = df.copy()
    changed_values = {}

    for column_name in columns:
            
            if df_cleaned[column_name].dtype not in ['float64', 'float32', 
                                                     'int64']:
                continue

            # Calculate IQR and bounds
            column_data = df_cleaned[column_name]
            q1 = column_data.quantile(0.25)
            q3 = column_data.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - iqr_multiplier * iqr
            upper_bound = q3 + iqr_multiplier * iqr

            # Identify outliers (align indices with the original DataFrame)
            outliers = (column_data < lower_bound) | (column_data > upper_bound)
            num_outliers = outliers.sum()
            print(f"{column_name}: {num_outliers} outliers detected.")

            # Handle outliers based on the strategy
            if strategy == 'mean':
                replacement_value = np.float32(column_data.mean())
                df_cleaned.loc[outliers, column_name] = replacement_value
            elif strategy == 'median':
                replacement_value = np.float32(column_data.median())
                df_cleaned.loc[outliers, column_name] = replacement_value
            elif strategy == 'mode':
                replacement_value = np.float32(column_data.mode()[0])
                df_cleaned.loc[outliers, column_name] = replacement_value
            elif strategy == 'quantile':
                df_cleaned.loc[column_data < lower_bound, column_name] = np.float32(q1)
                df_cleaned.loc[column_data > upper_bound, column_name] = np.float32(q3)
            elif strategy == 'cap':
                df_cleaned.loc[column_data < lower_bound, column_name] = lower_bound
                df_cleaned.loc[column_data > upper_bound, column_name] = upper_bound
            elif strategy == 'random':
                random_values = np.random.uniform(q1, q3, size=num_outliers).astype(
                    'float32')
                df_cleaned.loc[outliers, column_name] = random_values
            else:
                raise ValueError("Invalid strategy. Choose from 'mean', 'median', 'mode', 'quantile', 'cap', or 'random'.")

            # Track which values were changed
            changed_values[column_name] = num_outliers

            remaining_outliers = ((df_cleaned[column_name] < lower_bound) | (df_cleaned[column_name] > upper_bound)).sum()
            st.success(f" {column_name}: Outliers after handling -> {remaining_outliers}")

    return df_cleaned, changed_values



def handling_outliers_values_page():
    st.title("🧹 Handle Outliers")

    # Load data once
    if "df" not in st.session_state:
        st.session_state.df = pd.read_csv("Data/data.csv", sep=';')

    df = st.session_state.df

    attribute = st.selectbox("Select numeric attribute", df.select_dtypes(
        include=np.number).columns)
    strategy = st.selectbox("Select strategy",
         ("mean", "median", "mode", "quantile", "cap", "random"))

    # Visualize before cleaning
    st.subheader("Before cleaning")
    fig_before, ax_before = plt.subplots()
    sns.boxplot(x=df[attribute], ax=ax_before,  
                fliersize=3,    # size of outlier dots
                linewidth=1.2,color="lightcoral")
    st.pyplot(fig_before)

    if st.button("Handle Outliers"):
        cleaned_df, changed_values = handle_outliers(df, [attribute], strategy=strategy)
        st.success(f"✅ Outliers handled for **{attribute}** using **{strategy}** strategy.")
        st.write(f"Number of outliers handled: **{changed_values.get(attribute, 0)}**")

        # Visualize after cleaning
        st.subheader("After cleaning")
        fig_after, ax_after = plt.subplots()
        sns.boxplot(x=cleaned_df[attribute], ax=ax_after, 
                     fliersize=3,    # size of outlier dots
                     linewidth=1.2,
                    color="lightgreen")
        st.pyplot(fig_after)

        # Update df in session state
        st.session_state.df = cleaned_df

# --- Function for handling missing values ---
def handling_missing_values(df, attributes, choice):
    updated_df = df.copy()

    for attribute in attributes:
        if attribute not in updated_df.columns:
            st.warning(f"Attribute `{attribute}` not found in DataFrame.")
            continue

        # Check for missing values
        if updated_df[attribute].isna().sum() == 0:
            st.info(f"✅ No missing values found in `{attribute}`.")
            continue

        # Handle numeric vs non-numeric separately
        if pd.api.types.is_numeric_dtype(updated_df[attribute]):
            match choice:
                case 'Ignore the NaN values':
                    updated_df.dropna(subset=[attribute], inplace=True)

                case 'Replace by Mean':
                    updated_df[attribute].fillna(updated_df[attribute].mean(), inplace=True)

                case 'Replace by Median':
                    updated_df[attribute].fillna(updated_df[attribute].median(), inplace=True)

                case 'Replace using Bayes Formula':
                    overall_mean = updated_df[attribute].mean()
                    overall_std = updated_df[attribute].std()
                    nan_indices = updated_df[updated_df[attribute].isna()].index
                    simulated_values = np.random.normal(loc=overall_mean, 
                                                        scale=overall_std, 
                                                        size=len(nan_indices))
                    updated_df.loc[nan_indices, attribute] = simulated_values

        else:
            # For non-numeric columns
            if choice in ['Replace by Mean', 'Replace by Median', 
                          'Replace using Bayes Formula']:
                st.error(f"The chosen strategy `{choice}` is not applicable to non-numeric attribute `{attribute}`.")
            elif choice == 'Replace by Mode':
                if updated_df[attribute].mode().empty:
                    st.warning(f"No mode found for `{attribute}` — cannot replace NaN values.")
                else:
                    mode_value = updated_df[attribute].mode()[0]
                    updated_df[attribute].fillna(mode_value, inplace=True)
                    st.info(f"Missing values in `{attribute}` replaced with mode: `{mode_value}`")
            else:
                # Default: Ignore/drop missing values
                updated_df.dropna(subset=[attribute], inplace=True)


    return updated_df


# ----------
def handling_missing_values_page():
    st.title("🧹 Handling Missing Values")
    
    
    # Load DataFrame
    if "df" not in st.session_state:
        st.session_state.df = pd.read_csv("Data/data.csv", sep=';')

    df = st.session_state.df
    
    #df = pd.read_csv("Data/data - Copie.csv", sep=';')

    # Show basic info about missing values
    st.subheader("📋 Missing Values Overview")
    missing_summary = df.isna().sum()
    missing_df = pd.DataFrame({
        "Attribute": missing_summary.index,
        "Missing Values": missing_summary.values
    })
    st.dataframe(missing_df)

    # Check if there are any missing values
    if missing_summary.sum() == 0:
        st.success("🎉 Your dataset has no missing values!")
        return

    # User selects an attribute
    attribute = st.selectbox(
        "Select an attribute to handle missing values:",
        [col for col in df.columns if df[col].isna().sum() > 0]
    )

    if attribute:
        st.write(f"**Selected Attribute:** `{attribute}`")
        st.write(f"- Type: {df[attribute].dtype}")
        st.write(f"- Missing values: {df[attribute].isna().sum()}")

        # User selects strategy
        choice = st.selectbox(
            "Choose a handling strategy:",
            ['Ignore the NaN values', 'Replace by Mean', 'Replace by Median', 'Replace using Bayes Formula']
        )

        # Apply and show result
        if st.button("Apply Strategy"):
            updated_df = handling_missing_values(df, [attribute], choice)
            st.success(f"✅ Missing values in `{attribute}` handled using: {choice}")
            st.write(updated_df[attribute].head())

            st.session_state.df = updated_df

def sentiment_page():
 
    st.markdown("""
        <div style="text-align: center; color: #e74c3c; font-weight: bold; margin-top: 50px;">
            📝 Partagez un tweet pour que nous puissions l’analyser.
        </div>
    """, unsafe_allow_html=True)
    # Define constants
    #max_words = 10000
    max_len = 100
    sentiment_labels = ['Negative', 'Neutral', 'Positive', 'Irrelevant']

    # Load model and tokenizer 
    @st.cache_resource
    def load_sentiment_model():      
        
        model = load_model("Data/sentiment_model.h5")

        with open("Data/tokenizer.pkl", "rb") as f:
            tokenizer = pickle.load(f)
        return model, tokenizer

    model, tokenizer = load_sentiment_model()

   

    # User input
    user_text = st.text_area("Enter a sentence to analyze its sentiment:")

    if st.button("Analyze Sentiment"):
        if user_text.strip():
            # Preprocess input
            seq = tokenizer.texts_to_sequences([user_text])
            pad = pad_sequences(seq, maxlen=max_len)

            # Predict
            pred = model.predict(pad)
            sentiment_idx = np.argmax(pred)
            sentiment = sentiment_labels[sentiment_idx]
            confidence = pred[0][sentiment_idx]

            # Display result
            st.success(f"**Predicted Sentiment:** {sentiment} ({confidence:.2%} confidence)")
        else:
            st.warning("Please enter some text before analyzing.")


def image_classification_page():

    @st.cache_resource
    def load_image_model():
        model = load_model("Data/image_classification_model.h5")
        return model

    model = load_image_model()

    def preprocess_image(uploaded_file):
        # Open and resize image
        img = Image.open(uploaded_file).convert("RGB")
        img = img.resize((227, 227))  # same shape used during training  

        # Convert to array and normalize
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) # to create a batch containing one sample
        img_array = img_array / 255.0

        return img_array

    # Upload the image
    uploaded_image = st.file_uploader("📂 Upload your image",
                                       type=["jpg", "jpeg", "png"])

    if uploaded_image is not None:
        # Display image
        st.image(uploaded_image, caption="Uploaded Image", 
                 use_container_width=False, width=250)

        # Preprocess and predict
        preprocessed_img = preprocess_image(uploaded_image)
        prediction = model.predict(preprocessed_img)
        predicted_class = np.argmax(prediction, axis=1)[0]

        # Display result
        st.success(f"**Predicted class:** {predicted_class}")
    else:
        st.info("Please upload an image file to classify.")

def fetching_api_page():
    
    # Define the API endpoint
    API_URL = "https://jsonplaceholder.typicode.com/posts"

    st.title("API Data Fetcher")

    # Create a button to trigger the API call
    if st.button("Fetch Data"):
        try:
            # Make the API request
            response = requests.get(API_URL)
            response.raise_for_status()  # Raise an exception for bad status codes
        
            # Parse the JSON response
            data = response.json()

            st.subheader("Fetched Posts:")
            # Display the fetched data
        
            cols_per_row = 3
            for i in range(0, len(data[:9]), cols_per_row): #lignes 
                cols = st.columns(cols_per_row)
                for col, item in zip(cols, data[i:i+cols_per_row]): # colonnes                    
                    with col:
                        st.markdown(
                            f"""
                            <div style="border: 2px solid black; border-radius: 10px; padding: 20px; text-align: center; margin-bottom: 20px; height: 300px; display: flex; flex-direction: column; justify-content: space-between; background-color: #f9f9f9;">
                                <div style="font-weight: bold; font-size: 18px; margin-bottom: 10px;">{item['title']}</div>
                                <div style="font-size: 14px; color: #333;">{item['body']}</div>
                            </div>
                        """,
                        unsafe_allow_html=True
                    )

        except requests.exceptions.RequestException as e:
            st.error(f"Error fetching data: {e}")
        except ValueError:
            st.error("Error decoding JSON response.")


# Sidebar menu
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Home","Diffrent Input Fields","Data Visualization","Data Description","Handling outliers", "Handling Missing Values", "Text Classification App", "Image Classification App", "Fetching API"])

# Add submenus for each main menu option
if menu == "Home":
    home_page()

elif menu == "Diffrent Input Fields":
    inputs_page() 

elif menu == "Data Visualization":
    data_visualization_page() 

elif menu == "Data Description":
    data_description_page() 

elif menu == "Handling outliers":
    handling_outliers_values_page() 

elif menu == "Handling Missing Values":
    handling_missing_values_page() 

elif menu == "Text Classification App":
    sentiment_page() 

elif menu == "Image Classification App":
    image_classification_page() 

elif menu == "Fetching API":
    fetching_api_page()


    
