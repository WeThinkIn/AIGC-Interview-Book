# 60. 排列序列

困难 · 算法 · [原题](https://leetcode.cn/problems/permutation-sequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../59/README.md) · [下一题](../61/README.md)

按字典序排列 1 到 n 的所有排列，求第 k 个。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/permutation-sequence/submissions/764034920/) | 200/200 | 0 ms | 100.00% | 19.1 MB | 64.27% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用阶乘块直接定位第 k 个排列

先把名次改成从 0 开始。还有 m 个数字时，每个可选首位对应 (m−1)! 种后缀。商给出应该选的数字下标，余数是该块中的新名次。

### 为什么成立

每个首位的排列块大小相同并按首位递增排列。取商选定唯一一块，再对剩余数字重复相同问题。列表删除中间元素需要移动后续项。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

k 是从 1 开始的。第一个排列的偏移应为 0，最后一个排列的偏移是 n!−1。

### Python 3

```python
from math import factorial


class Solution:
    def getPermutation(self, n: int, k: int) -> str:
        digits = list("123456789"[:n])
        size = factorial(n)
        k -= 1
        result = []
        while digits:
            size //= len(digits)
            pos, k = divmod(k, size)
            result.append(digits.pop(pos))
        return "".join(result)
```

## C++ 与 Java 的实现细节

把名次减一后分解为阶乘进制。每个首数字覆盖 (n−1)! 个连续排列，用商选数字、余数定位下一级。顺序删除字符使时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    string getPermutation(int n, int k) {
        string nums = "123456789", out;
        int f = 1;
        for (int i = 2; i <= n; i++) f *= i;
        --k;
        for (int i = n; i > 0; i--) {
            f /= i;
            out += nums[k / f];
            nums.erase(k / f, 1);
            k %= f;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public String getPermutation(int n, int k) {
        StringBuilder pool = new StringBuilder("123456789"), out = new StringBuilder();
        int fact = 1;
        for (int i = 2; i <= n; i++) fact *= i;
        --k;
        for (int i = n; i > 0; i--) {
            fact /= i;
            int index = k / fact;
            out.append(pool.charAt(index));
            pool.deleteCharAt(index);
            k %= fact;
        }
        return out.toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 32 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
