import pandas as pd
import numpy as np
import re
import logging
from typing import Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def clean_text(value: Optional[str]) -> str:
    """
    Cleans a text string by removing leading/trailing whitespaces, 
    normalizing spaces/tabs/newlines, and removing control characters.
    Handles NaN/None safely by returning np.nan or empty string as needed,
    but here we return actual text or empty string depending on use case.
    In pandas, returning pd.NA or np.nan for missing data is better.
    """
    if pd.isna(value):
        return value
        
    # Convert to string and ensure UTF-8 safe (by encoding and decoding, ignoring errors)
    text = str(value).encode('utf-8', 'ignore').decode('utf-8')
    
    # Remove control characters (except common ones like newline/tab - but we normalize them next)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # Normalize multiple spaces, tabs, newlines into a single space
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def standardize_columns_and_text(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes dataframe column names and string content."""
    
    logger.info("Starting Column Standardization")
    
    # 1. Standardize Column Names
    original_cols = df.columns.tolist()
    
    # Lowercase, strip spaces, replace spaces with underscores
    new_cols = [str(col).strip().lower().replace(" ", "_") for col in original_cols]
    
    df.columns = new_cols
    
    renamed_cols = {orig: new for original, new in zip(original_cols, new_cols) if original != new}
    if renamed_cols:
        logger.info(f"Columns renamed: {renamed_cols}")
    else:
        logger.info("No columns needed renaming.")
        
    expected_cols = ['id', 'timestamp', 'source', 'rating', 'feedback_text']
    for col in expected_cols:
        if col not in df.columns:
            logger.warning(f"Expected column '{col}' is missing after standardization!")
            
    # 2. Clean String Columns (source and feedback_text)
    columns_to_clean = ['source', 'feedback_text']
    
    for col in columns_to_clean:
        if col in df.columns:
            logger.info(f"Cleaning string column: '{col}'")
            # Apply text normalization
            df[col] = df[col].apply(clean_text)
            # Ensure "non-strings" that got parsed as strings but were originally NaN are kept as NaN
            df[col] = df[col].replace('nan', np.nan)
            df[col] = df[col].replace('None', np.nan)
            
    logger.info("Column and string standardization complete.")
    
    return df

def process_file():
    input_file = 'customer_feedback_raw.csv'
    output_file = 'step2_standardized_data.csv'
    
    logger.info(f"Loading data from {input_file}")
    df = pd.read_csv(input_file)
    
    df = standardize_columns_and_text(df)
    
    logger.info(f"Saving standardized data to {output_file}")
    df.to_csv(output_file, index=False)
    
if __name__ == "__main__":
    process_file()
