from agent.embedder import get_embedding
from agent.matcher import cosine_similarity

def main():
    resume = input("Paste resume text: ")
    jd = input("Paste job description: ")

    emb1 = get_embedding(resume)
    emb2 = get_embedding(jd)

    score = cosine_similarity(emb1, emb2)
    print(f"\nSemantic Match Score: {round(score*100,2)}%")

if __name__ == "__main__":
    main()
