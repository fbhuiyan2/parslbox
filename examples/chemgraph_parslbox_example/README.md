# ChemGraph with ParslBox MCP on Polaris

ChemGraph connects to the ParslBox Model Context Protocol (MCP) server through `run_cg_pbx.py`, which uses `http://127.0.0.1:9005/mcp/`.

## Prerequisites

- ChemGraph in `chemgraph_env` and ParslBox in `parslbox_env`.
- `OPENAI_API_KEY` set, or available through ChemGraph's interactive prompt.
- A Polaris allocation and access to its compute node.

## 1. Start an interactive allocation

```bash
qsub -I -q debug -l select=1,walltime=60:00 -A your_account_name -l filesystems=eagle
ssh YOUR_COMPUTE_NODE_ID
```

## 2. Start the MCP server

From the ParslBox checkout, activate its environment and install the optional dependencies:

```bash
conda activate parslbox_env
pip install ".[agentic]"
python -m parslbox.mcp.mcp_server --port 9005
```

Port 9005 is required by the checked-in client. The server default is 9795. If you choose another port, pass it with `--port` and update the client URL to match.

The client uses loopback. Run both processes on the same compute node, or forward the selected port before running the client on another machine.

## 3. Run ChemGraph

In another terminal on the same compute node:

```bash
ssh YOUR_COMPUTE_NODE_ID
conda activate chemgraph_env

export http_proxy="proxy.alcf.anl.gov:3128"
export https_proxy="proxy.alcf.anl.gov:3128"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy=127.0.0.1,localhost,::1

python run_cg_pbx.py
```

Edit `prompt` in `run_cg_pbx.py` to try different requests. The file contains examples for adding, updating, removing, and filtering jobs. Its submission prompt is commented out with a `qsub doesn't work yet` note, so this example does not establish that scheduler submission works.
