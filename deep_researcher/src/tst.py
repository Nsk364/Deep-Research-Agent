
#from sentence_transformers import SentenceTransformer
#SentenceTransformer('all-MiniLM-L6-v2')
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoModelForCausalLM.from_pretrained('distilgpt2')
AutoTokenizer.from_pretrained('distilgpt2')