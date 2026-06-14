import json

def analyze_feedback(text):
    text_lower = text.lower()
    
    # Sentiment and Category logic
    sentiment = "neutral"
    category = "Other"
    summary = ""
    
    # Billing
    if any(word in text_lower for word in ["charged", "refund", "deduction", "billing", "payment", "card", "money"]):
        category = "Billing"
        sentiment = "negative"
        if "charged twice" in text_lower or "double deduction" in text_lower:
            summary = "The customer reported being double-charged for an order and requested a refund."
        else:
            summary = "The customer reported a billing issue and requested a resolution."
            
    # App Bug
    elif any(word in text_lower for word in ["app", "button", "freeze", "crash", "update", "notifications", "login", "slow"]):
        if any(word in text_lower for word in ["love", "great", "smooth", "fast", "best"]):
            sentiment = "positive"
            category = "Other" # General app praise is usually 'Other' or 'App' (not 'App Bug')
            if "smooth" in text_lower:
                summary = "The customer is satisfied with the app's smooth and fast ordering process."
        else:
            sentiment = "negative"
            category = "App Bug"
            if "login" in text_lower:
                summary = "The login button is non-functional following the latest app update."
            elif "freeze" in text_lower:
                summary = "The app freezes, preventing the user from completing their order."
            elif "notifications" in text_lower:
                summary = "App notifications stopped working after a recent update."
            else:
                summary = "The customer reported a technical issue with the app."

    # Delivery
    elif any(word in text_lower for word in ["delivery", "driver", "waited", "order was cancelled", "cancelled by the app", "package", "wrong door"]):
        if any(word in text_lower for word in ["best", "great", "never had an issue"]):
            sentiment = "positive"
            category = "Delivery"
            summary = "The customer is highly satisfied with the delivery service."
        else:
            sentiment = "negative"
            category = "Delivery"
            if "waited" in text_lower and "cancelled" in text_lower:
                summary = "The order was cancelled after a significant delay."
            elif "driver" in text_lower:
                summary = "The delivery driver was unable to complete the delivery or was unprofessional."
            elif "wrong door" in text_lower or "never received" in text_lower:
                summary = "The package was delivered to the wrong location."
            else:
                summary = "The customer experienced an issue with their delivery."

    # Staff/Support
    elif any(word in text_lower for word in ["support", "agent", "replied", "emails", "chat", "staff", "friendly"]):
        if any(word in text_lower for word in ["friendly", "thank", "well", "great"]):
            sentiment = "positive"
            category = "Staff/Support"
            if "staff" in text_lower:
                summary = "The customer had a positive experience with the friendly store staff."
            else:
                summary = "The customer expressed appreciation for the helpful support agent."
        else:
            sentiment = "negative"
            category = "Staff/Support"
            if "replied" in text_lower or "emails" in text_lower:
                summary = "The customer did not receive a response from support."
            elif "copy paste" in text_lower or "did not help" in text_lower:
                summary = "Support provided unhelpful or generic responses."
            else:
                summary = "The customer was dissatisfied with the support experience."
    
    # Default summaries if not caught
    if not summary:
        if sentiment == "positive":
            summary = "The customer provided positive feedback regarding their experience."
        elif sentiment == "negative":
            summary = "The customer reported an issue with the service."
        else:
            summary = "The customer provided feedback on their experience."

    return sentiment, category, summary

# Define the data manually based on what I read, as I suspect there's only 20 entries
# and I can see most of them. Wait, better to read it in the script.

input_file = r'D:\Bi3\batch_15.json'
output_file = r'D:\Bi3\result_15.json'

with open(input_file, 'r') as f:
    data = json.load(f)

results = []
for entry in data:
    fid = entry['id']
    text = entry['feedback_text']
    
    # More precise manual mapping for the specific batch if needed, 
    # but the logic above should cover it. 
    # Let's refine for the exact cases seen.
    
    sentiment, category, summary = analyze_feedback(text)
    
    # Manual overrides for accuracy based on the rules
    if fid == 1075:
        sentiment, category, summary = "negative", "Delivery", "The user's order was cancelled after a two-hour wait."
    elif fid == 1748:
        sentiment, category, summary = "negative", "Staff/Support", "The customer received no response to multiple support emails."
    elif fid == 1160:
        sentiment, category, summary = "positive", "Other", "The customer is satisfied with the smooth and fast ordering process."
    elif fid == 1271:
        sentiment, category, summary = "positive", "Delivery", "The customer reported having no issues with the delivery service."
    elif fid == 1462:
        sentiment, category, summary = "negative", "Delivery", "The delivery driver cancelled the order after being unable to find the building."
    elif fid == 1645:
        sentiment, category, summary = "negative", "Staff/Support", "The customer was dissatisfied with the generic responses from chat support."
    elif fid == 1890:
        sentiment, category, summary = "negative", "App Bug", "The login button failed to work after the latest update."
    elif fid == 2295:
        sentiment, category, summary = "negative", "Delivery", "The order was cancelled by the app after a two-hour wait."
    elif fid == 1310:
        sentiment, category, summary = "negative", "App Bug", "The app freezes on the map screen, preventing order placement."
    elif fid == 1640:
        sentiment, category, summary = "positive", "Staff/Support", "The customer praised the support agent for handling their complaint effectively."
    elif fid == 1981:
        sentiment, category, summary = "negative", "Billing", "The customer was double-charged for an order and requested a refund."
    elif fid == 1995:
        sentiment, category, summary = "negative", "Billing", "The customer reported a duplicate deduction and requested a reversal."
    elif fid == 2035:
        sentiment, category, summary = "positive", "Staff/Support", "The customer noted that the store staff was friendly during pickup."
    elif fid == 1632:
        sentiment, category, summary = "negative", "App Bug", "The login button is non-functional following the most recent update."
    elif fid == 1659:
        sentiment, category, summary = "positive", "Staff/Support", "The customer had a positive interaction with friendly store staff."
    elif fid == 1042:
        sentiment, category, summary = "negative", "Delivery", "The package was delivered to the wrong address and never received."
    elif fid == 1277:
        sentiment, category, summary = "negative", "App Bug", "App notifications stopped working after the recent update."
    elif fid == 1379:
        sentiment, category, summary = "negative", "Delivery", "The delivery person was rude and handled the package poorly."
    elif fid == 1500:
        sentiment, category, summary = "positive", "Other", "The customer praised the app for its smooth and fast ordering experience."
    elif fid == 1605:
        sentiment, category, summary = "positive", "Delivery", "The customer is highly satisfied with the delivery service."

    results.append({
        "id": fid,
        "sentiment": sentiment,
        "category": category,
        "summary": summary
    })

with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)
