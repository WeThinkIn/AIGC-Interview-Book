# 194. 转置文件

中等 · Shell · [原题](https://leetcode.cn/problems/transpose-file/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../193/README.md) · [下一题](../195/README.md)

将 file.txt 中等宽的字段矩阵按行列互换后输出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Bash](solution.sh) | [官网通过](https://leetcode.cn/problems/transpose-file/submissions/764163474/) | 18/18 | 53 ms | 79.26% | 4 MB | 57.45% |

</div>

## 按列号累积转置后的每一行

扫描每一行时，把第 i 个字段接到第 i 列对应的字符串末尾。读完后按编号依次打印各列。

### 为什么成立

同一下标的字符串按原行序收集了该列的所有字段，因此恰好构成转置后的一行。

时间复杂度为 `读取 O(L)，反复拷贝字符串时最坏 O(mL)，m 为行数`，辅助空间为 `O(L)`。

### 边界条件

首行单独赋值可避免开头多出空格。题目保证每行字段数相同。

### Bash

```bash
awk '{for(i=1;i<=NF;i++) col[i]=(NR==1 ? $i : col[i] " " $i)} END {for(i=1;i<=NF;i++) print col[i]}' file.txt
```

## 本地复核

Bash 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
