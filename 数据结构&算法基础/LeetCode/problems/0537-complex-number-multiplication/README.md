# 537. 复数乘法

[力扣中国站原题](https://leetcode.cn/problems/complex-number-multiplication/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/complex-number-multiplication/submissions/764147544/)已核对 56/56 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 9.84%。 [查看同语言对比](../../官方判题.md)

计算两个给定复数的积并按规定格式输出。

## 拆分实部与虚部后展开乘法

去掉结尾的 i，按固定分隔符加号拆成两个整数，展开乘法后分别合并实部和虚部。

## 为什么成立

两个虚部相乘时 i 的平方等于负一，所以实部为 ac−bd；两个交叉项都带 i，所以虚部为 ad+bc。

## Python 3 实现

```python
class Solution:
    def complexNumberMultiply(self, num1, num2):
        a, b = map(int, num1[:-1].split("+"))
        c, d = map(int, num2[:-1].split("+"))
        return f"{a * c - b * d}+{a * d + b * c}i"
```

时间为 O(1)，按题目固定数值范围，辅助空间为 O(1)。

## 对照实现 · 按加号分隔实部和虚部

只按第一个加号分隔，去掉虚部末尾的 i，负号交给整数解析处理。展开乘积后一次拼出字符串。

两个虚部的乘积为 −bd，实部因此为 ac−bd。其余交叉项的系数为 ad+bc，恰好是虚部。

时间为 O(1)，系数范围固定，辅助空间为 O(1)。输入 1+-1i 中加号仍是分隔符。结果的虚部即使为负，也要保留分隔用的加号。

```python
class Solution:
    def complexNumberMultiply(self, num1, num2):
        a, _, b = num1.partition("+")
        c, _, d = num2.partition("+")
        a, b, c, d = int(a), int(b[:-1]), int(c), int(d[:-1])
        return f"{a * c - b * d}+{a * d + b * c}i"
```

## 边界与验证

虚部为负时依旧保留加号，负号属于虚部整数本身。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
