# 1016. 子串能表示从 1 到 N 数字的二进制串

[力扣中国站原题](https://leetcode.cn/problems/binary-string-with-substrings-representing-1-to-n/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

判断字符串是否包含从一到 n 的每个整数的标准二进制表示。

## 只检查区间上半部分的二进制串

先用固定长度子串的可用窗口数排除不可能的范围，再只检查大于 n/2 的整数是否出现。

## 为什么成立

任一较小正整数不断翻倍，总能在不超过 n 时进入上半区。翻倍只会在二进制末尾追加零，因此原表示是某个已核对表示的前缀。上半区只有两种位长，最多有 2m 个不同窗口。

## Python 3 实现

```python
class Solution:
    def queryString(self, s, n):
        d = n.bit_length()
        if n - (1 << (d - 1)) + 1 > len(s) - d + 1:
            return False
        if n // 2 > 2 * len(s):
            return False
        for i in range(n, n // 2, -1):
            if format(i, "b") not in s:
                return False
        return True
```

时间为 最坏 O(m² log(m+1))，m 为字符串长度，辅助空间为 O(log(n+1))。

## 边界与验证

只匹配不带前导零的表示。检查最长位数 d 的候选数量，可以很快排除远大于字符串长度的 n。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
