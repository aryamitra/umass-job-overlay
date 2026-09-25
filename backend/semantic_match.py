from sentence_transformers import SentenceTransformer, util
from supabase import create_client

SUPABASE_URL = "https://fgocjegvvpkbgptigqzc.supabase.co"
SUPABASE_KEY = "sb_publishable_pIN1VXiiXFUPRQ96k09I5A_6pv8agaU"

JOBS = [
    {
        "job_id": "UM-001",
        "title": "Computer Technician",
        "department": "Information Technology",
        "description": "Help desk support, troubleshooting hardware, managing student accounts.",
    },
    {
        "job_id": "UM-002",
        "title": "Dining Common Cashier",
        "department": "UMass Dining",
        "description": "Customer service, handling cash registers, maintaining food station cleanliness.",
    },
    {
        "job_id": "UM-003",
        "title": "Social Media Assistant",
        "department": "University Relations",
        "description": "Creating Instagram graphics, writing post descriptions, scheduling weekly content.",
    },
    {
        "job_id": "UM-004",
        "title": "Lab Dishwasher",
        "department": "Chemistry",
        "description": "Washing glass beakers, sorting chemical inventory containers, maintaining safety logs.",
    },
]

RESUME = "I know Java and Python, want a tech job troubleshooting systems."


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

    texts = [f"{job['title']}: {job['description']}" for job in JOBS]
    job_embeddings = model.encode(texts, convert_to_tensor=True)

    rows = [
        {
            "job_id": job["job_id"],
            "title": job["title"],
            "department": job["department"],
            "description": job["description"],
            "is_work_study": False,
            "on_campus": True,
            "embedding": embedding.tolist(),
        }
        for job, embedding in zip(JOBS, job_embeddings.cpu())
    ]

    response = supabase.table("umass_jobs").upsert(rows, on_conflict="job_id").execute()
    print(f"Upserted {len(response.data)} rows into umass_jobs\n")

    resume_embedding = model.encode(RESUME, convert_to_tensor=True)
    scores = util.cos_sim(resume_embedding, job_embeddings)[0].tolist()
    ranked = sorted(zip(JOBS, scores), key=lambda x: x[1], reverse=True)

    print(f"Resume: {RESUME}\n")
    for rank, (job, score) in enumerate(ranked, start=1):
        print(f"{rank}. {job['title']:<25} {score:.4f}")


if __name__ == "__main__":
    main()
