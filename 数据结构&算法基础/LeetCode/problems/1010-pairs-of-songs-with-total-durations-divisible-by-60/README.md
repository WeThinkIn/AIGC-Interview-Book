# 1010. 总持续时间可被 60 整除的歌曲

[力扣中国站原题](https://leetcode.cn/problems/pairs-of-songs-with-total-durations-divisible-by-60/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

统计播放时长之和是六十倍数的歌曲下标对。

## 单次扫描累计互补余数

按时长除以六十的余数计数。遇到新歌时加上此前余数与它互补的歌曲数量，再把本次余数登记。

## 为什么成立

两数相加被六十整除当且仅当余数相反。每对歌曲在较晚的一首出现时计数一次。

## Python 3 实现

```python
class Solution:
    def numPairsDivisibleBy60(self, time):
        freq = [0] * 60
        ans = 0
        for x in time:
            ans += freq[-x % 60]
            freq[x % 60] += 1
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

余数为零或三十的歌曲可与同余数歌曲匹配。必须先查再加，避免匹配自身。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
