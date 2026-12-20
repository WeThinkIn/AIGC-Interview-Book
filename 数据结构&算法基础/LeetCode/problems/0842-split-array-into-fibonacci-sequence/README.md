# 842. 将数组拆分成斐波那契序列

[力扣中国站原题](https://leetcode.cn/problems/split-array-into-fibonacci-sequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

将数字串拆成至少三项的非负整数序列，使每项等于前两项之和。

## 只枚举前两个数，后续逐项核对

枚举前两项各自的结束位置。后面每个整数都已经唯一确定，把它转成十进制字符串并与当前位置匹配，直到串尾或出现矛盾。

## 为什么成立

任意合法拆法一定有两个合法的初始整数，题设上界限制了两个切点的范围。前两项确定后没有其他分支，依次匹配成功就能复原全部数字。

## Python 3 实现

```python
class Solution:
    def splitIntoFibonacci(self, num):
        n = len(num)
        limit = (1 << 31) - 1
        for i in range(1, min(n - 1, 11)):
            if i > 1 and num[0] == "0":
                break
            a = int(num[:i])
            if a > limit:
                break
            for j in range(i + 1, min(n, i + 11)):
                if j > i + 1 and num[i] == "0":
                    break
                b = int(num[i:j])
                if b > limit:
                    break
                seq = [a, b]
                pos = j
                while pos < n:
                    x = seq[-1] + seq[-2]
                    if x > limit:
                        break
                    part = str(x)
                    if not num.startswith(part, pos):
                        break
                    pos += len(part)
                    seq.append(x)
                if pos == n:
                    return seq
        return []
```

时间为 O(n)，按题设每个数至多十位，辅助空间为 O(n)。

## 边界与验证

前两项不能有多余前导零，后续元素也不能超过有符号 32 位上限。第二项之后必须留出至少一个字符。

本地通过 3 组公开输入和 88 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
