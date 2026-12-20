# 1371. 每个元音包含偶数次的最长子字符串

[力扣中国站原题](https://leetcode.cn/problems/find-the-longest-substring-containing-vowels-in-even-counts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

找出五种元音各自出现偶数次的最长连续子串。

## 用五位前缀奇偶状态找最远相等位置

每遇到元音就翻转对应位。为每一种前缀状态保存第一次出现的位置，后续出现时计算间距。

## 为什么成立

两个前缀的状态相同，说明中间每一种元音都翻转了偶数次。固定右端点时，最早的同状态位置给出最长区间。

## Python 3 实现

```python
class Solution:
    def findTheLongestSubstring(self, s):
        first = [len(s)] * 32
        first[0] = -1
        bits = {"a": 1, "e": 2, "i": 4, "o": 8, "u": 16}
        mask = best = 0
        for i, c in enumerate(s):
            mask ^= bits.get(c, 0)
            if first[mask] > i:
                first[mask] = i
            elif i - first[mask] > best:
                best = i - first[mask]
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

空前缀的掩码为零，对应下标负一。未出现的元音次数也是偶数。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
