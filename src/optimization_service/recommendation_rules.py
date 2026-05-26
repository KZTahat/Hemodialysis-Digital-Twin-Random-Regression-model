import re


def parse_recommendation_code(code):
    # Parse recommendation code format like QB+40, UFR-100, TT+20
    match = re.fullmatch(r"([A-Z]+)([+-])(\d+)", code.strip())

    if not match:
        return None

    parameter, direction, value = match.groups()

    return {
        "parameter": parameter,
        "direction": direction,
        "value": int(value),
    }


def get_priority(parameter, value):
    # Assign priority based on the selected high-impact recommendation
    if parameter == "UFR":
        return "high" if value >= 150 else "medium"

    if parameter == "TT":
        return "high" if value >= 20 else "medium"

    if parameter == "TMP":
        return "medium"

    if parameter in ["QB", "QD"]:
        return "low"

    return "low"


def build_message(parsed_code):
    # Convert weighted recommendation code into readable message
    parameter = parsed_code["parameter"]
    direction = parsed_code["direction"]
    value = parsed_code["value"]

    action = "increase" if direction == "+" else "decrease"

    if parameter == "UFR":
        return (
            f"Consider {action}ing the ultrafiltration rate by approximately "
            f"{value} ml/hr because it has a strong effect on fluid removal and session achievement."
        )

    if parameter == "TT":
        return (
            f"Consider extending the delivered treatment time by approximately "
            f"{value} minutes because treatment duration can improve total fluid removal and dialysis adequacy."
        )

    if parameter == "TMP":
        return (
            f"Review the pressure conditions and consider reducing the TMP or pressure load "
            f"by approximately {value} mmHg to reduce performance stress."
        )

    if parameter == "QB":
        return (
            f"Consider increasing the blood flow rate by approximately "
            f"{value} ml/min if clinically appropriate, mainly to support clearance improvement."
        )

    if parameter == "QD":
        return (
            f"Consider increasing the dialysate flow rate by approximately "
            f"{value} ml/min if clinically appropriate, mainly to support clearance improvement."
        )

    return f"Review parameter {parameter} and consider adjustment by {value}."


def generate_recommendation_summary(recommendation_codes):
    # Generate readable messages from selected high-impact recommendation codes
    if not recommendation_codes or recommendation_codes == "NO_ACTION":
        return {
            "recommendation_messages": "No adjustment is currently recommended.",
            "recommendation_priority": "none",
            "recommendation_count": 0,
        }

    codes = [
        code.strip()
        for code in recommendation_codes.split(",")
        if code.strip()
    ]

    messages = []
    priorities = []

    for code in codes:
        parsed_code = parse_recommendation_code(code)

        if parsed_code is None:
            continue

        messages.append(build_message(parsed_code))
        priorities.append(
            get_priority(
                parsed_code["parameter"],
                parsed_code["value"],
            )
        )

    if not messages:
        return {
            "recommendation_messages": "No valid recommendation code was found.",
            "recommendation_priority": "none",
            "recommendation_count": 0,
        }

    if "high" in priorities:
        final_priority = "high"
    elif "medium" in priorities:
        final_priority = "medium"
    else:
        final_priority = "low"

    return {
        "recommendation_messages": " ".join(messages),
        "recommendation_priority": final_priority,
        "recommendation_count": len(messages),
    }
