"""
Fallback data generator — creates a small CSV with the SAME columns as
the Kaggle suraj520 dataset, so the full pipeline is runnable before you
download the real file. Replace data/customer_support_tickets.csv with
the real Kaggle CSV for your submission.

Run:
    python -m src.make_sample_data
"""
import random
import pandas as pd
from faker import Faker

from src import config as C

fake = Faker()
random.seed(C.RANDOM_STATE)
Faker.seed(C.RANDOM_STATE)

TYPES = {
    "Technical issue": [
        "The {p} keeps crashing when I open it.",
        "I've forgotten my password and the reset link is not working.",
        "There is a software bug causing data loss in the {p} app.",
    ],
    "Billing inquiry": [
        "My invoice for the {p} looks wrong, I was overcharged.",
        "The salary deduction on my payslip does not match.",
        "I need a breakdown of the charges on my {p} account.",
    ],
    "Cancellation request": [
        "I want to cancel my {p} subscription immediately.",
        "Please close my account and stop all billing.",
    ],
    "Product inquiry": [
        "Does the {p} support integration with other tools?",
        "Can you tell me the specifications of the {p}?",
    ],
    "Refund request": [
        "I returned the {p} last week and want my refund.",
        "Requesting a refund for a duplicate charge on {p}.",
    ],
}
PRODUCTS = ["Dell XPS", "MacBook Pro", "Payroll Module", "HR Portal", "Samsung Galaxy"]
PRIORITIES = ["Low", "Medium", "High", "Critical"]


def main(n: int = 600) -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(1, n + 1):
        ttype = random.choice(list(TYPES))
        product = random.choice(PRODUCTS)
        desc = random.choice(TYPES[ttype]).format(p=product)
        rows.append({
            "Ticket ID": i,
            "Customer Name": fake.name(),
            "Customer Email": fake.email(),       # fabricated PII
            "Customer Age": random.randint(18, 70),
            "Customer Gender": random.choice(["Male", "Female", "Other"]),
            "Product Purchased": product,
            "Date of Purchase": fake.date(),
            "Ticket Type": ttype,                 # <- label
            "Ticket Subject": random.choice(
                ["Payment issue", "Installation support", "Login problem",
                 "Refund status", "Account cancellation"]),
            "Ticket Description": desc,
            "Ticket Status": random.choice(["Open", "Closed", "Pending"]),
            "Ticket Priority": random.choice(PRIORITIES),
            "Ticket Channel": random.choice(["Email", "Chat", "Phone", "Social media"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(C.RAW_CSV, index=False)
    print(f"[sample] Wrote {len(df)} rows -> {C.RAW_CSV}")
    print("[sample] NOTE: replace with the real Kaggle CSV for submission.")


if __name__ == "__main__":
    main()
