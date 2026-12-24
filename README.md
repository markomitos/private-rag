# private-rag
RAG with focus on working with private data

Quick start:
  1. Ensure Ollama is running locally (https://ollama.com)

  2. Pull models:

  ```
   ollama pull qwen3:8b
   ollama pull bge-m3
  ```
    
  3. Install dependencies:

  ```
   pip install langchain langchain-community langchain-chroma langchain-ollama chromadb pypdf
  ```
    
4. Drop your PDFs into ./data and run :

    ```
   python rag_demo.py
    ```

  5. Anytime you add, update, or remove PDFs, rebuild the index:

    ```
   python rag_demo.py --rebuild
    ```


Example: 
Q: What is the maximum temperature excursion for Compound X-102, and who must be notified?
------------------------------------------------------------
Compound X-102 can withstand a maximum temperature excursion of 15°C for no more than 4 hours during transit [SOP-ColdChain-v3.pdf, p. 7]. If an excursion exceeds this threshold, the QA Manager and the Sponsor's Clinical Supply Lead must be notified within 24 hours via the Deviation Portal (Form QA-09) [SOP-ColdChain-v3.pdf, p. 9].

Q: What is the recommended dosage of Compound X-102 for pediatric patients?
------------------------------------------------------------
I cannot find this in the approved documents.