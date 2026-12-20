# 1790. 仅执行一次字符串交换能否使两个字符串相等

[力扣中国站原题](https://leetcode.cn/problems/check-if-one-string-swap-can-make-strings-equal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断至多交换一个串中的两个位置能否让两串相等。

## 检查两处不匹配能否交叉对应

逐位记录不同的字符对，若有第三处不同就结束。只有完全一致或两处字符对互为逆序才成功。

## 为什么成立

一次交换最多改变两处。若原来不同，必须同时修复这两处，而互换后对应相等恰好要求两对字符交叉一致。

## Python 3 实现

```python
class Solution:
    def areAlmostEqual(self, s1, s2):
        diff = []
        for a, b in zip(s1, s2):
            if a != b:
                if len(diff) == 2:
                    return False
                diff.append((a, b))
        return not diff or len(diff) == 2 and diff[0] == diff[1][::-1]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

允许不做交换。只有一处不同也无法修复。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
