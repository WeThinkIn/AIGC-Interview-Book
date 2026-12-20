# 1915. 最美子字符串的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-wonderful-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

统计字符出现奇数次的种类最多为一种的非空子串。

## 用十位前缀奇偶掩码统计至多一个奇数频次

每个字母对应一个位，扫描时切换当前字母的位。统计历史前缀掩码与当前完全相同，或只差任意一位的数量。

## 为什么成立

两个前缀掩码异或就是中间子串的频次奇偶状态。结果为零或只有一个置位与题目条件等价，十一种状态互不重合。

## Python 3 实现

```python
class Solution:
    def wonderfulSubstrings(self, word):
        freq = [0] * 1024
        freq[0] = 1
        mask = ans = 0
        bits = [1 << i for i in range(10)]
        for c in word:
            mask ^= bits[ord(c) - 97]
            ans += freq[mask]
            for b in bits:
                ans += freq[mask ^ b]
            freq[mask] += 1
        return ans
```

时间为 O(10n)，辅助空间为 O(2¹⁰)。

## 边界与验证

空前缀的计数初始为一。先查询再插入当前前缀，避免计入空子串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
