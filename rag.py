import os
import logging
import time
from langchain_community.document_loaders import DirectoryLoader
from ragas.testset.generator import TestsetGenerator
from ragas.testset.evolutions import simple, reasoning, multi_context
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import pandas as pd
import openai
from tqdm import tqdm
import httpx
 
# Set up logging
logging.basicConfig(level=logging.DEBUG, filename='testset_generation.log', filemode='w',
                    format='%(asctime)s - %(levelname)s - %(message)s')
 
logging.info("Starting the document loading and test set generation process.")
 
# Set OpenAI API Key
os.environ["OPENAI_API_KEY"] = "Keys"
 
# Load Documents
loader = DirectoryLoader("reference blob storage function")
documents = loader.load()
for document in documents:
    document.metadata['filename'] = document.metadata['source']
 
# Function to generate a test case with retries
def generate_test_case_with_retries(generator, documents, test_size, distributions, max_retries=5):
    retries = 0
    while retries < max_retries:
        try:
            return generator.generate_with_langchain_docs(documents, test_size, distributions)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                retries += 1
                retry_after = e.response.headers.get('retry-after')
                if retry_after:
                    wait_time = float(retry_after)
                else:
                    wait_time = 2 ** retries  # Exponential backoff
                logging.warning(f"Rate limit exceeded. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                raise
    raise Exception(f"Failed to generate test case after {max_retries} retries.")
 
# Generate Test Set
try:
    generator_llm = ChatOpenAI(model="gpt-4")
    critic_llm = ChatOpenAI(model="gpt-4")
    embeddings = OpenAIEmbeddings()
 
    generator = TestsetGenerator.from_langchain(
        generator_llm,
        critic_llm,
        embeddings
    )
 
    logging.info("Starting test set generation.")
 
    csv_path = "blob_storage_function_data.csv"
    for i in tqdm(range(10), desc="Generating test set"):
        logging.info(f"Generating test case {i + 1} of 10")
        try:
            testset = generate_test_case_with_retries(generator, documents, test_size=5,
                                                      distributions={simple: 1.0, reasoning: 0.00,
                                                                     multi_context: 0.00})
            logging.info(f"Test case {i + 1} generated successfully.")
 
            # Convert to Pandas DataFrame and append to CSV
            df = testset.to_pandas()
            if i == 0:
                df.to_csv(csv_path, index=False, mode='w')  # Write header in the first iteration
                logging.info(f"CSV file created at {csv_path} with headers.")
            else:
                df.to_csv(csv_path, index=False, mode='a', header=False)  # Append data without writing the header
                logging.info(f"Appended test case {i + 1} to CSV file at {csv_path}.")
 
        except Exception as e:
            logging.error(f"Error generating test case {i + 1}: {e}", exc_info=True)
            break
 
    logging.info("Test set generation completed.")
except Exception as e:
    logging.error(f"Error generating test set: {e}", exc_info=True)
    testset = None
 
logging.info("Data Set generate Completd")
