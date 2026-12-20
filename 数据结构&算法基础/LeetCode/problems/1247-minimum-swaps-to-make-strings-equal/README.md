# 1247. 交换字符使得字符串相同

[力扣中国站原题](https://leetcode.cn/problems/minimum-swaps-to-make-strings-equal/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

两个字符串只含 x 和 y，每次从两串分别选一个位置交换，求使两串相等的最少次数。

## 将相同朝向的错位成对消除

统计第一串为 x、第二串为 y 的错位数及反向错位数。相同类别每两个用一次交换消除，如果两边各余一个，再用两次修正。

## 为什么成立

一次交换至多同时修正两个位置，且要同时修正必为同类错位。相反错位各余一个时，先交换同一下标使两者同类，再配对即可。

## Python 3 实现

```python
class Solution:
    def minimumSwap(self, s1, s2):
        xy = yx = 0
        for a, b in zip(s1, s2):
            if a != b:
                if a == "x":
                    xy += 1
                else:
                    yx += 1
        if (xy + yx) % 2:
            return -1
        return xy // 2 + yx // 2 + 2 * (xy % 2)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

错位总数为奇数说明某个字母的总次数为奇数，不能让两串一致。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数学 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
