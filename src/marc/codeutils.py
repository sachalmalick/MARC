from marc.errors import *
import os
import subprocess
import ast
from dataclasses import dataclass
from pathlib import Path

@dataclass
class CodeRequest:
    subm_id: str
    code: str
    code_dir: Path
    imgs_dir: Path
    pkl_dir: Path

HEADER_LINES = ["import marc.utils", "from cad_parts import *"]

def create_tmp_file(code_dir, subm_id):
    filename = f'{subm_id}.py'
    return os.path.join(code_dir, filename)

def get_tag_data(response, tag, func=None, format=""):
    tag_beg = f"<{tag}>"
    tag_end = f"</{tag}>"
    if((response.count(tag_beg) != 1) or (response.count(tag_end) != 1)):
        raise NoCodeError(f"Missing properly formatted data in <{tag}></{tag}> tags")
    start_idx = response.index(tag_beg) + len(tag_beg)
    end_idx = response.index(tag_end)
    data = response[start_idx:end_idx]
    if(func == None):
        return data
    try:
        data = func(data)
    except Exception as e:
        raise InvalidData(f'The {tag} tags must contain only {format}')
    return data

def parse_code(response):
    code_beg = "<code>"
    code_end = "</code>"
    if((response.count(code_beg) != 1) or (response.count(code_end) != 1)):
        raise NoCodeError("All code should be contained in the <code></code> tags")
    start_idx = response.index(code_beg) + len(code_beg)
    end_idx = response.index(code_end)
    code = response[start_idx:end_idx]
    if(len(code) < 2):
        raise NoCodeError("All code should be contained in the <code></code> tags")
    return parse_and_format_code(code)

def parse_and_format_code(generated_code):
    try:
        tree = ast.parse(generated_code)
        formatted_code = ast.unparse(tree)
        return formatted_code
    except SyntaxError as e:
        raise CodeSyntaxError("Invalid syntax in generated code")

def write_lines(f, lines):
    for line in lines:
        f.write(line + "\n")

def write_code(code_request, code):
    fn = create_tmp_file(code_request.code_dir, code_request.subm_id)
    f = open(fn, "w")
    write_lines(f, HEADER_LINES)
    f.write(code)
    f.write("\n")
    imgs_path = str(code_request.imgs_dir)
    pkl_file = str(Path(code_request.pkl_dir) / Path(code_request.subm_id + ".pkl"))
    eval_line = 'print("successfully ran ' + fn + '")'
    render_line = f'render(cad_seq, output_dir="{imgs_path}")'
    save_cad_line = f'save_cad(cad_seq, "{pkl_file}")'
    write_lines(f, ["cad_seq = cad.to_cad()", render_line, save_cad_line, eval_line])
    f.close()
    return fn

def execute_code(fn):
    cmd = f'python3 {fn}'
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, shell=True)
    out, err = p.communicate()
    eval_line = "successfully ran " + fn
    print(str(out))
    if(not eval_line in str(out)):
        raise CodeExecutionError(str(out))
    return str(out)
    
def try_code_submission(code_request: CodeRequest):
    code = parse_code(code_request.code)
    fn = write_code(code_request, code)
    return execute_code(fn)