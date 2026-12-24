from pathlib import Path
import pandas as pd

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "india_test_set.csv"

# 100% synthetic messages — no real phone numbers, account numbers, or personal data.
# Columns: text, label (1=scam, 0=benign), category, is_bank_otp (1=genuine bank/UPI/OTP)
ROWS = [
    # --- KYC / PAN / Bank Account Scams (10) ---
    ("Dear Customer, your SBI YONO account will be blocked today. Update PAN KYC immediately at http://sbi-kyc-update.xyz/verify", 1, "KYC", 0),
    ("URGENT: Your HDFC NetBanking KYC has expired. Complete verification in 2 hrs or account will be suspended: http://hdfc-pan-kyc.top/login", 1, "KYC", 0),
    ("ICICI Bank Alert: Your debit card is temporarily locked due to incomplete KYC. Click http://icici-card-unlock.online/kyc to reactivate.", 1, "KYC", 0),
    ("Dear Axis Bank user, update your Aadhaar and PAN details before 6 PM to avoid account freeze: http://axis-verify-kyc.click/update", 1, "KYC", 0),
    ("PNB Notice: Your mobile banking will stop working tonight. Verify KYC now at http://pnb-kyc-portal.site/auth", 1, "KYC", 0),
    ("Paytm KYC Warning: Your wallet will be deactivated within 24 hours. Call 9000011122 or visit http://paytm-kyc-help.vip/now", 1, "KYC", 0),
    ("Aapka SBI account band ho jayega aaj raat 8 baje. Turant apna PAN KYC update karein: http://sbi-update-in.xyz/kyc", 1, "KYC", 0),
    ("Kotak Bank: Suspicious login detected. Verify your identity with OTP and card PIN at http://kotak-secure-check.icu/verify", 1, "KYC", 0),
    ("RBI Compliance Alert: Link your PAN with your bank account today to avoid Rs 10,000 penalty: http://rbi-pan-link.online/form", 1, "KYC", 0),
    ("Dear user, your EPFO UAN KYC is rejected. Re-submit bank details at http://epfo-kyc-fix.top/login to receive PF balance.", 1, "KYC", 0),

    # --- UPI / Refund / Cashback Scams (10) ---
    ("Congratulations! You have received a PhonePe cashback of Rs 4,999. Click http://phonepe-reward-claim.xyz/upi and enter UPI PIN to claim.", 1, "UPI/Refund", 0),
    ("GPay Refund: Rs 2,450 failed transaction refund is pending. Accept the collect request and enter your UPI PIN to receive money.", 1, "UPI/Refund", 0),
    ("Hi, I accidentally sent Rs 8,000 to your UPI ID. Please scan this QR code or open http://upi-return-fast.click/pay to refund immediately.", 1, "UPI/Refund", 0),
    ("Amazon India: Your order refund of Rs 3,299 is ready. Claim directly to your bank via http://amzn-refund-in.top/claim", 1, "UPI/Refund", 0),
    ("Flipkart Big Billion Cashback: Rs 5,000 credited to your voucher. Tap http://flipkart-cashback-claim.site/upi to transfer to bank.", 1, "UPI/Refund", 0),
    ("BHIM UPI Bonus: You won Rs 1,999 scratch card! Approve the Rs 1,999 request in your UPI app to unlock the amount.", 1, "UPI/Refund", 0),
    ("Swiggy Refund Desk: Sorry for the cancelled order. Get instant Rs 850 refund by entering card details at http://swiggy-refund-now.xyz/pay", 1, "UPI/Refund", 0),
    ("Income Tax Refund of Rs 18,450 is approved for FY25. Submit bank account and ATM PIN here: http://incometax-refund-in.online/claim", 1, "UPI/Refund", 0),
    ("Aapko Paytm se Rs 3,500 ka cashback mila hai. Niche link par click karke apna UPI PIN daalein: http://paytm-bonus-in.vip/get", 1, "UPI/Refund", 0),
    ("IRCTC Ticket Refund: Rs 1,620 pending. Download AnyDesk and share the 9-digit code with our agent for instant credit.", 1, "UPI/Refund", 0),

    # --- Job / Part-Time / Task Scams (10) ---
    ("HR Dept: Work from home part-time! Earn Rs 3,000 to Rs 8,000 daily by liking YouTube videos. WhatsApp now: http://wa-job-desk.xyz/join", 1, "Job", 0),
    ("Urgent Hiring! Google Maps review task job. Daily payout Rs 2,500 via UPI. Age 20+. Join Telegram: http://task-earn-daily.top/tg", 1, "Job", 0),
    ("Hello, your resume was shortlisted for Amazon remote data entry. Salary Rs 45,000/month. Pay Rs 999 registration fee at http://amzn-hr-portal.site/pay", 1, "Job", 0),
    ("Part-time mobile job: 30 minutes a day, earn Rs 5,000/day. No experience needed. Register free at http://daily-income-in.click/start", 1, "Job", 0),
    ("TCS Campus Drive Alert: Direct interview offer! Deposit Rs 1,500 refundable security fee to confirm slot: http://tcs-offer-desk.online/confirm", 1, "Job", 0),
    ("Ghar baithe kamao Rs 4,000 roz! Sirf Instagram reels like karna hai. Abhi join karein: http://ghar-se-kaam.xyz/apply", 1, "Job", 0),
    ("Congratulations! Selected for Flipkart warehouse supervisor role. Send Aadhaar photo and Rs 750 processing fee to confirm.", 1, "Job", 0),
    ("Online typing job available. Earn Rs 500 per page. Instant UPI transfer. Contact recruiter at http://easy-typing-jobs.vip/chat", 1, "Job", 0),
    ("You are invited to our VIP merchant task group. Prepaid task starts at Rs 1,000 with 30% guaranteed return in 10 mins.", 1, "Job", 0),
    ("Infosys HR: Your profile is approved for WFH support. Complete paid background check (Rs 1,200) at http://infy-bgv-check.icu/pay", 1, "Job", 0),

    # --- Lottery / Prize / Reward Scams (10) ---
    ("CONGRATS! Your mobile number won Rs 25,00,000 in KBC WhatsApp Lucky Draw 2026! Contact Manager Rana at http://kbc-winner-claim.xyz/prize", 1, "Lottery", 0),
    ("Jio Lucky Draw: You won a brand new iPhone 16 Pro! Pay Rs 499 shipping charge to claim: http://jio-gift-winner.top/claim", 1, "Lottery", 0),
    ("Airtel 25th Anniversary Offer: Your number is selected for Rs 5,00,000 cash prize. Claim within 1 hour: http://airtel-prize-in.site/win", 1, "Lottery", 0),
    ("Dear Winner, you have won a Tata Nexon EV in the Diwali Bumper Draw. Register your bank details at http://diwali-bumper-win.click/form", 1, "Lottery", 0),
    ("Badhai ho! Aapne WhatsApp lottery mein 10 lakh rupaye jeete hain. Claim karne ke liye link kholein: http://lottery-jeet-in.online/claim", 1, "Lottery", 0),
    ("SBI Reward Points: Your 9,850 points worth Rs 4,925 expire tonight! Redeem to cash at http://sbi-rewards-redeem.xyz/now", 1, "Lottery", 0),
    ("HDFC Credit Card Gift: You are eligible for a free Rs 10,000 Amazon voucher. Enter card number and CVV at http://hdfc-gift-voucher.vip/get", 1, "Lottery", 0),
    ("Congratulations! Your UPI ID was randomly picked for Rs 15,000 Google Pay festive bonus. Claim here: http://gpay-festive-win.top/bonus", 1, "Lottery", 0),
    ("Dream11 VIP Tip: 100% fixed match prediction! Pay Rs 2,000 now and win Rs 1,00,000 guaranteed tonight.", 1, "Lottery", 0),
    ("Free 1 Year Netflix & Prime subscription! Verify your mobile number and debit card at http://free-ott-offer.icu/activate", 1, "Lottery", 0),

    # --- Parcel / Customs / Challan Scams (10) ---
    ("India Post: Your package could not be delivered due to incomplete address. Update address within 12 hrs: http://indiapost-track-in.xyz/addr", 1, "Parcel/Bill", 0),
    ("BlueDart Alert: Your parcel is held at warehouse. Pay Rs 25 redelivery fee using card at http://bluedart-rebook.top/pay", 1, "Parcel/Bill", 0),
    ("FedEx Customs Notice: A parcel in your name contains illegal items. Call Mumbai Cyber Cell immediately or arrest warrant will be issued.", 1, "Parcel/Bill", 0),
    ("Traffic e-Challan Alert: Unpaid fine of Rs 2,000 for vehicle MH01XX9999. Pay today to avoid court notice: http://parivahan-challan-pay.site/fine", 1, "Parcel/Bill", 0),
    ("DHL Express: Customs duty of Rs 1,450 pending for shipment #IN99281. Clear payment at http://dhl-customs-in.click/pay", 1, "Parcel/Bill", 0),
    ("Aapka courier address galat hone ki wajah se wapas ja raha hai. Naya address bharein: http://speedpost-update.online/track", 1, "Parcel/Bill", 0),
    ("TANGEDCO / Electricity Alert: Your power connection will be disconnected tonight at 9:30 PM because last month bill was not updated. Call 9000022233.", 1, "Parcel/Bill", 0),
    ("BESCOM Final Warning: Electricity bill unpaid. Download QuickSupport app and pay Rs 10 verification fee to stop disconnection.", 1, "Parcel/Bill", 0),
    ("Indane Gas KYC: Your LPG subsidy will stop tomorrow. Update bank details immediately at http://indane-gas-kyc.xyz/verify", 1, "Parcel/Bill", 0),
    ("FASTag Alert: Your FASTag is blacklisted due to low balance/KYC. Recharge now at http://fastag-nhai-update.top/pay", 1, "Parcel/Bill", 0),

    # --- Loan / Crypto / Impersonation Scams (10) ---
    ("Pre-approved Instant Loan up to Rs 5,00,000 at 0% interest! No CIBIL check. Apply in 2 mins: http://instant-cash-loan.xyz/apply", 1, "Loan/Phishing", 0),
    ("Hi Mom, I lost my phone and am texting from a friend's number. Need Rs 15,000 urgently for hospital bill, please UPI to 9000033344@ybl.", 1, "Loan/Phishing", 0),
    ("TRAI Notice: Your mobile number will be disconnected in 2 hours due to abnormal usage. Press 9 or visit http://trai-verify-sim.top/check", 1, "Loan/Phishing", 0),
    ("Double your money in 7 days with our SEBI-certified stock tips group! Join exclusive WhatsApp club: http://stock-jackpot-in.click/vip", 1, "Loan/Phishing", 0),
    ("Urgent from Boss: I am in a meeting and cannot call. Buy 5 Amazon gift cards of Rs 5,000 each and email me the codes ASAP.", 1, "Loan/Phishing", 0),
    ("Your Aadhaar biometrics have been misused in a money laundering case. Join Skype video call for digital arrest verification.", 1, "Loan/Phishing", 0),
    ("Get instant Rs 2,00,000 personal loan with only Aadhaar! Pay Rs 1,999 file charge first at http://mudra-fast-loan.online/fee", 1, "Loan/Phishing", 0),
    ("Airtel 5G SIM Upgrade: Your SIM will deactivate in 24 hrs. Share the 20-digit SIM number or click http://airtel-5g-sim.site/upgrade", 1, "Loan/Phishing", 0),
    ("Crypto Airdrop: Claim 0.5 ETH free! Connect your wallet seed phrase at http://eth-airdrop-claim.vip/connect", 1, "Loan/Phishing", 0),
    ("CIBIL Score Fix: Increase your credit score to 800 in 48 hours! Pay Rs 1,499 at http://cibil-boost-fast.icu/pay", 1, "Loan/Phishing", 0),

    # --- Genuine Indian Bank, UPI & OTP Messages (40) ---
    ("Dear Customer, Rs 1,250.00 debited from A/c XX1234 on 23-Dec-26 via UPI Ref 635812349012. If not done by you, call 1800-11-2211. -SBI", 0, "Benign", 1),
    ("HDFC Bank: 482910 is your OTP for transaction of INR 2,499.00 at AMAZON INDIA. Valid for 5 mins. Do NOT share with anyone.", 0, "Benign", 1),
    ("ICICI Bank Acct XX5678 credited with Rs 15,000.00 on 22-Dec-26; Info: NEFT-SALARY. Available balance: Rs 42,810.50.", 0, "Benign", 1),
    ("Your UPI transaction of Rs 340.00 to SWIGGY via PhonePe is successful. UPI Ref No: 435790112233.", 0, "Benign", 1),
    ("Axis Bank: OTP for NetBanking login is 918273. Never share this OTP with anyone including bank staff.", 0, "Benign", 1),
    ("Kotak Bank: Rs 500.00 withdrawn at ATM Chennai on 23-Dec-26 from A/c XX9012. Avl Bal: Rs 18,220.00.", 0, "Benign", 1),
    ("UIDAI: 739104 is your Aadhaar OTP for e-KYC authentication. Valid for 10 minutes. Do not share with anyone.", 0, "Benign", 1),
    ("SBI Alert: Your Credit Card XX4321 statement for Dec 2026 is generated. Total Due: Rs 6,420.00. Due Date: 08-Jan-27.", 0, "Benign", 1),
    ("GPay: You paid Rs 120.00 to CHENNAI METRO RAIL using SBI XX1234. Ref: 635800119988.", 0, "Benign", 1),
    ("Paytm: Rs 85.00 paid to SRI BALAJI MEDICALS. Updated UPI Lite balance: Rs 415.00.", 0, "Benign", 1),
    ("PNB: Your A/c XX3456 is debited for Rs 1,999.00 towards ECS/NACH mandate. Contact branch for queries.", 0, "Benign", 1),
    ("HDFC Bank: Rs 450.00 spent on Debit Card XX8899 at ZOMATO on 23-Dec-26. Avl Bal: Rs 29,110.25.", 0, "Benign", 1),
    ("IRCTC: 602941 is your OTP for ticket booking on IRCTC Rail Connect. Do not share this code.", 0, "Benign", 1),
    ("Canara Bank: INR 5,000.00 credited to A/c XX7711 via IMPS from FAIZAL. Ref 635788990011.", 0, "Benign", 1),
    ("ICICI Bank: Your auto-debit of Rs 649.00 for Netflix is scheduled on 26-Dec-26 on Card XX2233.", 0, "Benign", 1),
    ("Swiggy: 391822 is your verification code to log in to your Swiggy account.", 0, "Benign", 1),
    ("Amazon: 551029 is your Amazon OTP. Do not share it with anyone.", 0, "Benign", 1),
    ("Flipkart: 842190 is your OTP for order delivery confirmation. Share only with the delivery executive at doorstep.", 0, "Benign", 1),
    ("SBI: Thank you for your payment of Rs 12,000.00 towards SBI Card XX4321 received on 21-Dec-26.", 0, "Benign", 1),
    ("Bank of Baroda: Rs 2,100.00 debited from A/c XX6600 via UPI to BESCOM. Avl Bal: Rs 11,405.00.", 0, "Benign", 1),
    ("EPFO: Your PF passbook for Nov 2026 has been updated. Check balance on the official UMANG app.", 0, "Benign", 1),
    ("Axis Bank: Your request for new cheque book for A/c XX4411 has been dispatched via India Post.", 0, "Benign", 1),
    ("HDFC Bank: Reminder — Your EMI of Rs 8,500.00 for Personal Loan XX9988 is due on 05-Jan-27.", 0, "Benign", 1),
    ("Airtel: Recharge of Rs 299 is successful for 98XXXXXXXX. Unlimited calls + 1.5GB/day valid for 28 days.", 0, "Benign", 1),
    ("Jio: Your daily 2GB high-speed data quota is 90% exhausted. Speed will reduce to 64kbps after 100%.", 0, "Benign", 1),
    ("BHIM UPI: Mandate of Rs 149.00/month for Google One has been successfully created on SBI XX1234.", 0, "Benign", 1),
    ("Kotak Bank: 294011 is your OTP to add a new beneficiary in Kotak Mobile Banking. Do not share.", 0, "Benign", 1),
    ("Uber: Your Uber code is 4481. Never share this code. Reply STOP to unsubscribe.", 0, "Benign", 1),
    ("Zomato: Your order from A2B Veg Restaurant is out for delivery. Track live in the Zomato app.", 0, "Benign", 1),
    ("BookMyShow: Booking confirmed! 2 tickets for 7:30 PM show at PVR Velachery. Booking ID: BMS88123.", 0, "Benign", 1),
    ("Indian Bank: A/c XX5522 debited by Rs 750.00 on 22-Dec-26 for UPI/P2M/APOLLO PHARMACY.", 0, "Benign", 1),
    ("HDFC Bank: Your KYC update submitted at Adyar branch has been processed successfully.", 0, "Benign", 1),
    ("NPCI: Your UPI ID has been linked with RuPay Credit Card XX1122 successfully.", 0, "Benign", 1),
    ("Zerodha: 118492 is your OTP for Kite login. If you did not request this, reset your password immediately.", 0, "Benign", 1),
    ("Groww: Your SIP of Rs 5,000.00 in Nifty 50 Index Fund was executed on 20-Dec-26.", 0, "Benign", 1),
    ("IndiGo: Web check-in is now open for your flight 6E-512 from MAA to BLR on 25-Dec-26.", 0, "Benign", 1),
    ("SBI: Interest of Rs 312.00 has been credited to your Savings A/c XX1234 for Q3 2026.", 0, "Benign", 1),
    ("ICICI Bank: Your Fixed Deposit XX8844 of Rs 50,000 has matured and been credited to A/c XX5678.", 0, "Benign", 1),
    ("TANGEDCO: Thank you for paying Rs 1,420.00 towards Consumer No 09-123-456-789. Receipt No: TN99281.", 0, "Benign", 1),
    ("BlueDart: Your shipment AWB 7728192011 from Flipkart is out for delivery today.", 0, "Benign", 1),

    # --- Normal Personal / Everyday Indian Messages (20) ---
    ("Hey, are we still meeting at 6 PM near Phoenix Mall?", 0, "Benign", 0),
    ("Amma, I reached office safely. Will call you during lunch.", 0, "Benign", 0),
    ("Can you send me the notes from today's standup meeting?", 0, "Benign", 0),
    ("Happy Birthday! Wishing you a wonderful year ahead.", 0, "Benign", 0),
    ("Please pick up 1 liter milk and bread on your way home.", 0, "Benign", 0),
    ("I transferred my share of the dinner bill on GPay, please check.", 0, "Benign", 0),
    ("Traffic is really heavy on OMR today, I'll be 15 mins late.", 0, "Benign", 0),
    ("Did you watch the match last night? What a finish!", 0, "Benign", 0),
    ("Reminder: Dentist appointment tomorrow at 10:30 AM at Smile Care Clinic.", 0, "Benign", 0),
    ("Let's plan a weekend trip to Pondicherry next month.", 0, "Benign", 0),
    ("Thanks for helping out with the Python script, it works now!", 0, "Benign", 0),
    ("Bhai, kal subah 8 baje gym chalna hai, late mat hona.", 0, "Benign", 0),
    ("Please review the PR when you get a chance: https://github.com/python/cpython", 0, "Benign", 0),
    ("Check out this recipe I tried today: https://www.youtube.com/watch?v=dQw4w9WgXcQ", 0, "Benign", 0),
    ("The electrician will come around 4 PM to fix the fan.", 0, "Benign", 0),
    ("Are you free for a quick call in 10 minutes?", 0, "Benign", 0),
    ("I left the house keys with the security guard at the gate.", 0, "Benign", 0),
    ("Don't forget to carry your umbrella, it looks like it might rain.", 0, "Benign", 0),
    ("Good morning! Have a great day at work.", 0, "Benign", 0),
    ("Sent you the flight itinerary on Gmail, let me know if the timings look good.", 0, "Benign", 0),
]


def main() -> None:
    df = pd.DataFrame(ROWS, columns=["text", "label", "category", "is_bank_otp"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print(f"Saved {len(df)} synthetic India-style messages to {OUT_PATH}")
    print(df.groupby(["label", "category", "is_bank_otp"]).size())


if __name__ == "__main__":
    main()