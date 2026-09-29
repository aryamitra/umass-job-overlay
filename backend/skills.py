"""Skill catalogue shared by the scraper (job side) and the API (resume side)."""
import re

# Core tasks / tools surfaced in the summary and the `skills` column.
SKILL_PATTERNS = [
    ("Python", r"\bpython\b"),
    ("Java", r"\bjava\b(?!script)"),
    ("JavaScript", r"\bjavascript\b"),
    ("HTML/CSS", r"\bhtml\b|\bcss\b"),
    ("SQL", r"\bsql\b"),
    ("Excel", r"\bexcel\b|spreadsheet"),
    ("Microsoft Office", r"microsoft office|\bms office\b|\bword\b.*\bpowerpoint\b"),
    ("Google Workspace", r"google (?:docs|sheets|drive|workspace)"),
    ("Adobe Creative Suite", r"\badobe\b|photoshop|illustrator|indesign|premiere"),
    ("Canva", r"\bcanva\b"),
    ("Graphic Design", r"graphic|design(?:ing)? (?:flyers|posters|graphics)"),
    ("Video Editing", r"video (?:editing|production)"),
    ("Social Media", r"social media|instagram|tiktok"),
    ("Web Development", r"wordpress|web ?site (?:updates|maintenance)|web development"),
    ("IT Support", r"help ?desk|troubleshoot|tech(?:nical)? support|it support"),
    ("Data Entry", r"data entry"),
    ("Research", r"\bresearch\b"),
    ("Customer Service", r"customer service|greet|front[- ]of[- ]house|hospitality"),
    ("Cash Handling", r"\bcash\b|register|point of sale|\bpos\b|payments"),
    ("Food Prep", r"food prep|prep cook|line cook|kitchen"),
    ("Food Service", r"\bserver?s?\b|food service|dining|wait staff"),
    ("Childcare", r"child ?care|babysit|nanny|toddler|\bkids\b|children"),
    ("Tutoring", r"\btutor"),
    ("Instruction", r"\binstruct|\bteach|lesson plan"),
    ("CPR/First Aid", r"\bcpr\b|first aid|\baed\b"),
    ("Lifeguard Certification", r"lifeguard"),
    ("Driving", r"driver'?s license|driving record|own transportation|\bdrive\b"),
    ("Lab Skills", r"laborator|\blab\b|beaker|lab safety"),
    ("Cleaning", r"\bclean(?:ing|s|ed)?\b(?!\s+driving)|sanitiz|dish"),
    ("Physical Labor", r"lifting|landscap|yard ?work|gardening|garden (?:beds|work|tasks)|hauling|digging"),
    ("Event Support", r"\bevents?\b"),
    ("Office Admin", r"clerical|filing|reception|front desk|office work"),
    ("Scheduling", r"(?:manag|coordinat|maintain|handl)\w*\s+(?:the\s+|a\s+)?schedul|\bschedul\w*\s+(?:appointments|meetings|posts|content|events)"),
    ("Bilingual", r"bilingual|spanish|mandarin|portuguese"),
]
SKILL_REGEXES = [(name, re.compile(pattern, re.I)) for name, pattern in SKILL_PATTERNS]


def extract_skills(text: str) -> list[str]:
    return [name for name, regex in SKILL_REGEXES if regex.search(text)]
