# 2138. 将字符串拆分为若干长度为 k 的组

[力扣中国站原题](https://leetcode.cn/problems/divide-a-string-into-groups-of-size-k/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

从左到右每 k 个字符组成一组，末组不足时用指定字符从右侧补满。

## 固定步长切片后补足末组

按步长 k 取子串，用左对齐操作把长度不足 k 的子串补齐。

## 为什么成立

各段起点依次相差 k，原串每个字符恰好被取一次。完整组的长度已经是 k，只有末尾的短组会被填充。

## Python 3 实现

```python
class Solution:
    def divideString(self, s, k, fill):
        return [s[i : i + k].ljust(k, fill) for i in range(0, len(s), k)]
```

时间为 O(n + k)，辅助空间为 O(k)，不计返回值。

## 边界与验证

长度正好整除 k 时没有额外分组。若 k 大于字符串长度，只生成一组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
