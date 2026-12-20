# 2564. 子字符串异或查询

[力扣中国站原题](https://leetcode.cn/problems/substring-xor-queries/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

对每次异或要求，找二进制值满足等式的最短子串，等长时优先最左。

## 提前收集查询目标，枚举无前导零的短串

将等式两端再异或一次，得到要找的值。记录第一个零，再从每个一出发按位延长，最多检查目标的最大位数，只保存查询所需的值。

## 为什么成立

正整数去掉前导零后表示唯一而且最短。起点递增使每个值第一次出现时就有最小的左端点。

## Python 3 实现

```python
class Solution:
    def substringXorQueries(self, s, queries):
        keys = {a ^ b for a, b in queries}
        width = max(keys).bit_length()
        found = {}
        p = s.find("0")
        if p >= 0:
            found[0] = [p, p]
        for i, c in enumerate(s):
            if c == "0":
                continue
            x = 0
            for j in range(i, min(i + width, len(s))):
                x = (x << 1) + (s[j] == "1")
                if x in keys and x not in found:
                    found[x] = [i, j]
        return [found.get(a ^ b, [-1, -1]) for a, b in queries]
```

时间为 O(nw+q) 期望时间，w 为最大查询目标的位数，至少按一位计，辅助空间为 O(q)，不计输出。

## 边界与验证

零的最短表示是单个零。若目标从未出现，左右下标都返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
