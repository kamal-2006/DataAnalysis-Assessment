import json

input_file = r'D:\Bi3\batch_10.json'
output_file = r'D:\Bi3\result_10.json'

with open(input_file, 'r') as f:
    data = json.load(f)

results = []

sentiment_map = {
    "positive": ["fantastic", "best", "great", "well done", "love", "smooth", "helpful", "five stars", "easy", "quick", "thank you", "well done"],
    "negative": ["deduction", "reversed", "spilled", "nobody", "stopped working", "does nothing", "cancelled", "did not apply", "disconnected", "drains", "crashing", "missing", "rude", "threw", "not arrived", "charged", "fee", "freezes", "late", "cold"]
}

category_keywords = {
    "Billing": ["card", "deduction", "reversed", "coupon", "price", "paid", "checkout", "fee", "charged", "subscription"],
    "App Bug": ["app", "notifications", "login", "update", "button", "crashing", "cart", "battery", "drains", "version", "map screen", "freezes"],
    "Delivery": ["delivery", "reached me", "spilled", "missing", "arrived", "late", "driver", "bag"],
    "Staff/Support": ["agent", "support", "customer care", "emails", "replied", "priya", "vikram", "care"]
}

for item in data:
    text = item['feedback_text']
    id = item['id']
    text_lower = text.lower()
    
    sentiment = "neutral"
    if any(word in text_lower for word in sentiment_map["positive"]):
        sentiment = "positive"
    elif any(word in text_lower for word in sentiment_map["negative"]):
        sentiment = "negative"
    elif "average" in text_lower:
        sentiment = "neutral"

    category = "Other"
    for cat, keywords in category_keywords.items():
        if any(word in text_lower for word in keywords):
            category = cat
            break
            
    # Professional Summaries
    summaries = {
        2090: "The customer is highly satisfied with the app's performance and reliability.",
        2137: "Customer reported a double charge on their card and requested a reversal.",
        2199: "User reported an average experience and suggested room for improvement.",
        1206: "The order was delivered with food spilled inside the bag.",
        1391: "Customer praised the delivery service as the best in their city.",
        1442: "The support team failed to respond to multiple customer emails.",
        1527: "Application notifications stopped functioning following the latest update.",
        1649: "The login button is non-functional in the most recent app version.",
        1789: "Customer expressed overall satisfaction with the fresh food delivery.",
        1792: "The order was automatically cancelled by the app after a long wait.",
        1793: "The discount coupon was not applied correctly at the time of checkout.",
        2088: "User commended the team for a smooth and quick checkout process.",
        2106: "Customer service disconnected the call after a lengthy wait time.",
        1117: "The customer appreciates the fast and smooth ordering process.",
        1062: "The updated app version is causing significant battery drain.",
        1389: "Support agent provided quick and effective resolution to the customer's issue.",
        1423: "Customer reported excessive battery consumption in the new app version.",
        1565: "The application crashes consistently when attempting to access the cart.",
        1701: "The delivery was incomplete with items missing from the order.",
        1805: "User reported excessive battery drain issues with the latest app update.",
        2017: "Customer inquired about an unapproved service fee charged to their account.",
        2324: "Driver cancelled the order after being unable to locate the delivery address.",
        1813: "Customer expressed high satisfaction with the local delivery service.",
        1543: "Support failed to provide a response to multiple customer inquiries.",
        1129: "Customer reported unprofessional and rude behavior by the delivery personnel.",
        1192: "User praised the application for its ease of use and efficient checkout.",
        1323: "Order was incorrectly marked as delivered despite not being received.",
        1332: "Customer continues to experience excellent service from the delivery team.",
        1685: "User provided a five-star rating for the app's reliability and performance.",
        1947: "Application error led to the cancellation of an order after a long wait.",
        2176: "Customer complained about significant battery consumption in the new version.",
        2333: "The latest update is causing rapid battery depletion during grocery orders.",
        2381: "Notification system is currently non-functional after the recent update.",
        2478: "User reported that the update broke the application's notification feature.",
        1169: "Customer expressed frustration over an order cancelled by the app after two hours.",
        1178: "Delivery service was rated as the best by the customer due to consistent quality.",
        1399: "Support agent was commended for their helpfulness and quick problem resolution.",
        1674: "Food items were damaged due to spills during the delivery process.",
        1963: "Application notifications failed to work following the latest software update.",
        1172: "App performance issues, including screen freezes, prevented order placement.",
        1480: "Customer reported a significant delivery delay resulting in cold food.",
        1949: "User is extremely satisfied with the app's reliability and overall experience.",
        1966: "Customer expressed gratitude for the efficient support provided by the agent.",
        2330: "The login functionality is broken in the latest version of the application.",
        2357: "User reported that the recent update disabled all app notifications.",
        2390: "Customer experienced poor service due to a late delivery and cold food.",
        1990: "User is pleased with the smooth and fast ordering experience on the app.",
        1530: "Customer reported a delivery discrepancy where the order was missing.",
        1927: "User was incorrectly charged for a subscription that had been cancelled.",
        1968: "Coupon application failure resulted in the customer paying the full price."
    }

    summary = summaries.get(id, f"Customer feedback regarding {category} issues.")

    results.append({
        "id": id,
        "sentiment": sentiment,
        "category": category,
        "summary": summary
    })

with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)
