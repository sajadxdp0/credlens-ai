# NorthPeak Financial — Consumer Credit Policy (Demo)

This is a fictional demo lender's policy, shipped with CredLens AI so the
policy copilot can answer questions with citations. It encodes the same
risk logic the synthetic loan book was generated from.

## Eligibility and credit score bands

Applicants must be 21 or older, resident in the lending footprint, and have a
measurable credit bureau score. Indicative bands: 720+ prime pricing;
660–719 standard; 580–659 enhanced monitoring and income verification;
below 580 requires a compensating factor (low debt-to-income, secured loan,
or verified employment of 3+ years) and second-officer review.

## Debt-to-income and affordability

Debt-to-income (DTI) is total monthly debt service divided by verified gross
monthly income. The standard ceiling is 43% DTI; above 43% the application
needs a documented exception. Affordability also considers the proposed loan:
a loan-to-income ratio above 0.50 requires a shorter term or a smaller amount.
Credit utilisation above 70% of revolving limits is treated as affordability
stress even when the bureau score is acceptable.

## Income and employment verification

Income must be verified through payroll data, employer confirmation, or
documented self-employment income averaged over two years. The verification
channel matters: broker-originated applications receive enhanced income
verification because historical default rates are higher in that channel.
Less than 12 months in the current role requires either a co-borrower or a
smaller first loan.

## Delinquency and recent credit behaviour

Any delinquency in the last 24 months reduces the maximum approvable amount;
two or more delinquencies require 12 consecutive clean months before a new
unsecured loan. More than three hard inquiries in six months pauses new
unsecured credit for 90 days unless the inquiries are rate-shopping for a
mortgage or auto loan.

## Pricing and interest rates

Interest pricing is risk-based: the rate reflects the calibrated probability
of default plus funding and servicing costs. Indicatively, each additional
10 percentage points of default probability adds roughly 250–300 basis
points to the APR, capped by usury limits in the applicant's state. Pricing
must be disclosed together with the reason codes that produced it.

## Adverse action and decline reasons

When an application is declined or priced worse than prime, the applicant
receives the principal reason codes in plain language: for example a low
credit score, high debt-to-income, high credit utilisation, recent
delinquencies, insufficient verifiable income relative to the loan amount,
or too many recent inquiries. Reason codes must come from the actual model
drivers for that applicant — never from a generic list.

## Privacy, fairness and model governance

Age and region are never used as model inputs; they are retained only for
fairness monitoring slices reviewed quarterly by Compliance. Every score,
reason code, policy answer and override is logged. The model is recalibrated
when calibration error drifts, and a full retraining review is triggered if
population stability index (PSI) exceeds 0.25 on any core feature or if the
disparate-impact screening ratio falls below 0.80 for any monitored group.
