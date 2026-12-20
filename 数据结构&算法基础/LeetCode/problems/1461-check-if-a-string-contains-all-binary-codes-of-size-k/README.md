# 1461. 检查一个字符串是否包含所有长度为 K 的二进制子串

[力扣中国站原题](https://leetcode.cn/problems/check-if-a-string-contains-all-binary-codes-of-size-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

判断输入是否包含全部长度为 k 的二进制字符串。

## 滚动位掩码标记长度为 k 的二进制串

先检查窗口总数能否覆盖所有编码。逐位左移并保留最低 k 位，把第一次见到的编码标记为已覆盖。

## 为什么成立

固定长度的二进制串与零到 2ᵏ−1 的整数一一对应，滚动掩码保存的就是最新窗口的值。所有编码都曾出现时恰好满足要求。

## Python 3 实现

```python
class Solution:
    def hasAllCodes(self, s, k):
        need = 1 << k
        if len(s) - k + 1 < need:
            return False
        mask = need - 1
        seen = bytearray(need)
        value = 0
        for i, c in enumerate(s):
            value = ((value << 1) & mask) | (c == "1")
            if i >= k - 1 and not seen[value]:
                seen[value] = 1
                need -= 1
                if not need:
                    return True
        return False
```

时间为 O(n+2ᵏ)，辅助空间为 O(2ᵏ)。

## 边界与验证

最初不足 k 位时不能标记。前导零属于编码的一部分，使用固定宽度可保留其含义。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 有向无环图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
