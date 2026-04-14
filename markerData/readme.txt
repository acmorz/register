
每个子文件夹包括内容为：

*.ply文件：原始文件

*_UpperJaw/*_LowerJaw.obj文件：原始文件直接转换的obj文件

*_upper/*_lower.obj：上一步的不带扫描杆的obj文件，通过PCA对齐得到的obj文件

*_upper/*_lower.json：上一步的obj文件，通过推理得到的json标签文件