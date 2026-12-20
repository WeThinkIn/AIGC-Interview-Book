# 282. 给表达式添加运算符

[力扣中国站原题](https://leetcode.cn/problems/expression-add-operators/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0201-0300.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/expression-add-operators/submissions/764145720/)已核对 25/25 个用例。运行时间 35 ms，击败 **100.00%**，内存 19.3 MB，击败 88.57%。 [查看同语言对比](../../官方判题.md)

在数字串相邻位置选择连接、加、减或乘，列出所有等于目标且无非法前导零的表达式。

## 保留上一个带符号乘积，处理乘法优先级

每次枚举下一个操作数的结束位置，同时维护当前总值和最后一个带符号的乘积。加入乘法时先从总值扣除末项，再加回末项乘以新数的结果。

## 为什么成立

加减会开启新的带符号项，乘法只改变最后一项。这个表示让每一步都遵循正常运算优先级，每一种合法表达式又对应唯一的数字切分和运算符选择。

## Python 3 实现

```python
class Solution:
    def addOperators(self, num, target):
        answer = []

        def search(i, expr, total, term):
            if i == len(num):
                if total == target:
                    answer.append(expr)
                return
            x = 0
            for j in range(i, len(num)):
                if j > i and num[i] == "0":
                    break
                x = x * 10 + ord(num[j]) - 48
                digits = num[i : j + 1]
                if i == 0:
                    search(j + 1, digits, x, x)
                else:
                    search(j + 1, expr + "+" + digits, total + x, x)
                    search(j + 1, expr + "-" + digits, total - x, -x)
                    search(
                        j + 1, expr + "*" + digits, total - term + term * x, term * x
                    )

        search(0, "", 0, 0)
        return answer
```

时间为 O(n·4ⁿ) 上界，辅助空间为 O(n²) 含路径字符串。

## 对照实现 · 预存候选数字并用剩余位数给搜索剪枝

预先列出每个位置可切出的整数。搜索中把已结算的加减项与最后一个带符号乘积拆开保存，最后一段直接判断三个运算的结果。

把相邻两段非负十进制数拼接，所得值不小于两段的和或积。因此剩余串能形成的各乘积绝对值之和不超过其整串数值 R。若最后一项为 t，未结算的贡献绝对值至多为 |t| + max(1, |t|)·R，越界分支可跳过。

时间为 最坏 O(n·4ⁿ)，辅助空间为 O(n³)，不含输出。数字零只能单独成段。预存 O(n²) 个片段包含 O(n³) 个字符，题目限制长度不超过十。

```python
class Solution:
    def addOperators(self, num, target):
        n = len(num)
        choices = []
        for i in range(n):
            end = i + 1 if num[i] == "0" else n
            choices.append(
                [(j, int(num[i:j]), num[i:j]) for j in range(i + 1, end + 1)]
            )
        suffix = [int(num[i:]) for i in range(n)]
        ans = []

        def dfs(i, base, last, text):
            rest = suffix[i]
            if abs(target - base) > abs(last) + max(1, abs(last)) * rest:
                return
            for j, x, digits in choices[i]:
                v = base + last
                if j == n:
                    if v + x == target:
                        ans.append(text + "+" + digits)
                    if v - x == target:
                        ans.append(text + "-" + digits)
                    if base + last * x == target:
                        ans.append(text + "*" + digits)
                else:
                    dfs(j, v, x, text + "+" + digits)
                    dfs(j, v, -x, text + "-" + digits)
                    dfs(j, base, last * x, text + "*" + digits)

        for i, x, digits in choices[0]:
            if i < n:
                dfs(i, 0, x, digits)
            elif x == target:
                ans.append(digits)
        return ans
```

## 边界与验证

以零开始的操作数只能是单个零。减号后的末项必须为负数，否则继续乘法时会恢复出错误的符号。

本地通过 3 组公开输入和 67 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
