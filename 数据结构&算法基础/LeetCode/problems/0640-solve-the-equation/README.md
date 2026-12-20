# 640. 求解方程

[力扣中国站原题](https://leetcode.cn/problems/solve-the-equation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/solve-the-equation/submissions/764150596/)已核对 59/59 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 61.70%。 [查看同语言对比](../../官方判题.md)

解一元一次方程，区分整数解、无解和有无穷多解。

## 分别合并等号两侧的系数与常数

把减法改写为加上负项，每侧扫描得到变量系数与常数。移项后只需处理一次整除或两项相等判断。

## 为什么成立

若左侧为 ax+b、右侧为 cx+d，移项得到 (a−c)x=d−b。系数非零时题目保证解为整数，系数相同时则完全由两边常数决定。

## Python 3 实现

```python
class Solution:
    def solveEquation(self, equation):
        def parse(side):
            a = b = 0
            for item in side.replace("-", "+-").split("+"):
                if not item:
                    continue
                if item[-1] == "x":
                    t = item[:-1]
                    a += 1 if not t else -1 if t == "-" else int(t)
                else:
                    b += int(item)
            return a, b

        l, r = equation.split("=")
        a, b = parse(l)
        c, d = parse(r)
        if a == c:
            return "Infinite solutions" if b == d else "No solution"
        return "x=" + str((d - b) // (a - c))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

x 与 −x 隐含的系数分别为一和负一，0x 的系数仍为零。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 线性代数 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
