# 1542. 找出最长的超赞子字符串

[力扣中国站原题](https://leetcode.cn/problems/find-longest-awesome-substring/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

求能通过重排变成回文串的最长连续数字子串长度。

## 用十位奇偶掩码枚举相差至多一位的前缀

每个前缀用十位表示数字计数的奇偶性，记录状态最早出现的位置。对每个右端点查相同状态及只翻转一位的十个状态。

## 为什么成立

可重排为回文当且仅当最多一种数字出现奇数次。两个前缀异或后给出区间奇偶状态，只有零或单个置位时可行。对固定右端选最早位置最长。

## Python 3 实现

```python
class Solution:
    def longestAwesome(self, s):
        first = [len(s)] * 1024
        first[0] = -1
        bits = [1 << i for i in range(10)]
        state = ans = 0
        for i, x in enumerate(s):
            state ^= bits[ord(x) - 48]
            if first[state] > i:
                first[state] = i
            ans = max(ans, i - first[state])
            for bit in bits:
                d = i - first[state ^ bit]
                if d > ans:
                    ans = d
        return ans
```

时间为 O(10n)，辅助空间为 O(2¹⁰)。

## 边界与验证

空前缀为零状态。允许没有奇数次数字，也允许恰有一种数字位于回文中心。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
