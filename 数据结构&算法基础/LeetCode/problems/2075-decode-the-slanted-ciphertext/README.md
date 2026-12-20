# 2075. 解码斜向换位密码

[力扣中国站原题](https://leetcode.cn/problems/decode-the-slanted-ciphertext/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

给定按行读出的斜向填充文本及行数，恢复原始文本。

## 按行优先存储的对角步长还原字符

算出矩阵列宽，从首行各列依次作为斜线起点。每次向右下走一步在线性编码中跨越列宽加一，读取到行边界或列边界后换下一条。

## 为什么成立

从首行第 j 列出发能读取的格子数为行数与剩余列数的较小者。该次序与原填入次序一致，拼接后去除末尾补齐的空格即可恢复。

## Python 3 实现

```python
class Solution:
    def decodeCiphertext(self, encodedText, rows):
        cols = len(encodedText) // rows
        return "".join(
            encodedText[j : j + min(rows, cols - j) * (cols + 1) : cols + 1]
            for j in range(cols)
        ).rstrip(" ")
```

时间为 O(L)，L 为编码长度，辅助空间为 O(L)，含拼接缓存。

## 边界与验证

原文可以含开头和内部空格，只能去掉尾随空格。列宽为零时返回空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
