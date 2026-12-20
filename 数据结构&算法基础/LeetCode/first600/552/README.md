# 552. 学生出勤记录 II

困难 · 算法 · [原题](https://leetcode.cn/problems/student-attendance-record-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../551/README.md) · [下一题](../553/README.md)

统计长度为 n 且符合奖励条件的出勤记录数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/student-attendance-record-ii/submissions/764054638/) | 59/59 | 15 ms | 95.65% | 19.1 MB | 82.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 六状态转移矩阵快速幂

先按缺勤零次或一次分组，每组再按末尾连续迟到零、一、两天排序。矩阵每行表示下一天进入该状态的来源，使用二进制快速幂推进 n 天。

### 为什么成立

到场会清空连续迟到，迟到只能接在尾部少于两次迟到的状态之后，缺勤只能从未缺勤组转入且清空迟到。三种扩展互斥，矩阵逐步相乘正好计数每种合法记录一次。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

初始只有空记录一种，最后把六项求和。中间乘法也要取模。

### Python 3

```python
class Solution:
    def checkRecord(self, n):
        mod = 10**9 + 7

        def multiply(a, b):
            cols = list(zip(*b))
            return [
                [sum(x * y for x, y in zip(row, col)) % mod for col in cols]
                for row in a
            ]

        step = [
            [1, 1, 1, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ]
        v = [[1], [0], [0], [0], [0], [0]]
        while n:
            if n & 1:
                v = multiply(step, v)
            n >>= 1
            if n:
                step = multiply(step, step)
        return sum(row[0] for row in v) % mod
```

## C++ 与 Java 的实现细节

缺勤次数只有零和一，末尾连续迟到次数只有零、一、二，共六个状态。把合法的出勤、缺勤和迟到转移写成固定矩阵，按 n 的二进制位做快速幂。乘法用 64 位并及时取模，时间 O(log n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int checkRecord(int n) {
        int mod = 1000000007;
        long long a[6][6] = {}, v[6] = {1};
        for (int i = 0; i < 6; i++) {
            a[i / 3 * 3][i] = 1;
            if (i < 3) a[3][i] = 1;
            if (i % 3 < 2) a[i + 1][i] = 1;
        }
        while (n > 0) {
            if ((n & 1) != 0) {
                long long w[6] = {};
                for (int i = 0; i < 6; i++)
                    for (int j = 0; j < 6; j++)
                        w[i] = (w[i] + a[i][j] * v[j]) % mod;
                copy(w, w + 6, v);
            }
            n >>= 1;
            if (n == 0) break;
            long long b[6][6] = {};
            for (int i = 0; i < 6; i++)
                for (int k = 0; k < 6; k++)
                    for (int j = 0; j < 6; j++)
                        b[i][j] = (b[i][j] + a[i][k] * a[k][j]) % mod;
            for (int i = 0; i < 6; i++)
                copy(b[i], b[i] + 6, a[i]);
        }
        long long ans = 0;
        for (long long x : v)
            ans += x;
        return (int)(ans % mod);
    }
};
```

### Java

```java
class Solution {
    public int checkRecord(int n) {
        int mod = 1000000007;
        long[][] a = new long[6][6];
        long[] v = {1, 0, 0, 0, 0, 0};
        for (int i = 0; i < 6; i++) {
            a[i / 3 * 3][i] = 1;
            if (i < 3) a[3][i] = 1;
            if (i % 3 < 2) a[i + 1][i] = 1;
        }
        while (n > 0) {
            if ((n & 1) != 0) {
                long[] w = new long[6];
                for (int i = 0; i < 6; i++)
                    for (int j = 0; j < 6; j++)
                        w[i] = (w[i] + a[i][j] * v[j]) % mod;
                v = w;
            }
            n >>= 1;
            if (n == 0) break;
            long[][] b = new long[6][6];
            for (int i = 0; i < 6; i++)
                for (int k = 0; k < 6; k++)
                    for (int j = 0; j < 6; j++)
                        b[i][j] = (b[i][j] + a[i][k] * a[k][j]) % mod;
            a = b;
        }
        long ans = 0;
        for (long x : v)
            ans += x;
        return (int) (ans % mod);
    }
}
```

## 本地复核

Python 3 通过 3 + 13 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
