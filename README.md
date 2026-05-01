## Environment
The runtime environment is in the requirements.txt
so you can
``` bash
pip install -r requirements.txt
```
At least two GPUs are needed.

**Warning:** 
You may need to install datasets and add a http proxy (maybe) to run the example script that simply use GSM8K. 
``` bash
pip install datasets
```
This package is only used for simply loading GSM8K. 
For real usage, users should prepare their own data, so datasets is not a strict requirement.

**BTW**：if datasets is not installed and you do not load dataset in file, the generate process has no data, so the training process (as well as ref process) is always **waiting for batch**.

## Usage
### Now, if you have three GPUs or more, you will have a better choice!!!
Run the following command:
``` bash
CUDA_VISIBLE_DEVICES=7 python ref_server.py
```
This just uses one GPU to collect and run the reference model.

In *grpo_vllm_one.py*, set the generation device index ​relative to the visible devices​ in next step:
``` bash
gen_device = 1
```
Then, open another bash:
``` bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6 deepspeed grpo_vllm_one.py
```
