# 195. 第十行

简单 · Shell · [原题](https://leetcode.cn/problems/tenth-line/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../194/README.md) · [下一题](../196/README.md)

只输出 file.txt 的第十行，文件不足十行时不输出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Bash](solution.sh) | [官网通过](https://leetcode.cn/problems/tenth-line/submissions/764163554/) | 7/7 | 19 ms | 69.75% | 3.8 MB | 98.77% |

</div>

## 读到第十行后立即结束

关闭 sed 的默认打印行为，在第十行执行打印并退出，无需遍历剩余文件。

### 为什么成立

只有行号恰好为十时才执行输出，而退出命令阻止继续读取无关行。

时间复杂度为 `O(L₁₀)，L₁₀ 为至多前十行总长度`，辅助空间为 `O(w)，w 为所读最长行长度`。

### 边界条件

不足十行时不会触发打印。也可以用 awk 的行号条件后接 print 和 exit，或使用 head 取前十行再用 tail 配合行数检查。

### Bash

```bash
sed -n '10{p;q;}' file.txt
```

## 本地复核

Bash 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
