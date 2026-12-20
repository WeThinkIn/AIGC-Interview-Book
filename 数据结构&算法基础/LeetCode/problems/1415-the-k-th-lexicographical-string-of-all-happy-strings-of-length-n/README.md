# 1415. 长度为 n 的开心字符串中字典序第 k 小的字符串

[力扣中国站原题](https://leetcode.cn/problems/the-k-th-lexicographical-string-of-all-happy-strings-of-length-n/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

从相邻字符不同的三字母字符串中，求长度为 n 的第 k 个字典序结果。

## 按等长字典序区块直接定位字符

首位有三种选择，之后每位有两种。若当前字符之后还剩 i 位，每个可选字符对应长度为 2 的 i 次方的连续区块。

## 为什么成立

固定前缀后不同候选按字符顺序形成互不交错的区块，整除区块长度得到当前选择，余数就是所在区块内的新序号。

## Python 3 实现

```python
class Solution:
    def getHappyString(self, n, k):
        k -= 1
        if k >= 3 * (1 << (n - 1)):
            return ""
        out = []
        choices = "abc"
        for i in range(n - 1, -1, -1):
            j, k = divmod(k, 1 << i)
            c = choices[j]
            out.append(c)
            choices = "abc".replace(c, "")
        return "".join(out)
```

时间为 O(n)，辅助空间为 O(n)，含结果缓冲。

## 边界与验证

先减一转换为零基排名。超出总数返回空串，长度为一时仍有三个候选。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
