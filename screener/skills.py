"""Dictionary-based skill extraction. Add your own skills and aliases here."""
import re

SKILLS = {
    "Python": ["python"], "Java": ["java"], "C++": ["c++"], "JavaScript": ["javascript"],
    "TypeScript": ["typescript"], "SQL": ["sql", "mysql", "postgresql", "sqlite"],
    "NLP": ["nlp", "natural language processing"], "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"], "TF-IDF": ["tf-idf", "tfidf"],
    "Sentence Transformers": ["sentence transformers", "sentence-transformers", "sbert"],
    "Transformers": ["hugging face", "huggingface", "bert"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "PyTorch": ["pytorch"], "TensorFlow": ["tensorflow"],
    "FastAPI": ["fastapi", "fast api"], "Flask": ["flask"], "Django": ["django"],
    "Streamlit": ["streamlit"], "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs"], "Spring Boot": ["spring boot"],
    "REST APIs": ["rest api", "rest apis", "restful"], "Docker": ["docker"],
    "Kubernetes": ["kubernetes"], "AWS": ["aws", "amazon web services"], "Azure": ["azure"],
    "Git": ["git"], "Linux": ["linux"], "MongoDB": ["mongodb"], "Excel": ["excel"],
    "Power BI": ["power bi"], "Tableau": ["tableau"],
}

PATTERNS = {
    # Boundaries stop "java" matching "javascript" and "git" matching "github".
    name: re.compile(
        r"(?<![\w+#-])(?:" + "|".join(map(re.escape, aliases)) + r")(?![\w+#]|-\w)", re.I)
    for name, aliases in SKILLS.items()
}


def extract_skills(text: str) -> set[str]:
    return {name for name, pattern in PATTERNS.items() if pattern.search(text)}
