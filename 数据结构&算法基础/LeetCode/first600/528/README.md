# 528. 按权重随机选择

中等 · 算法 · [原题](https://leetcode.cn/problems/random-pick-with-weight/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../527/README.md) · [下一题](../529/README.md)

按照各下标权重占总权重的比例随机返回下标。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/random-pick-with-weight/submissions/764053868/) | 57/57 | 54 ms | 73.04% | 24.4 MB | 28.53% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把每个权重映射到等概率整数区间

计算累计权重，在从零到总权重减一的整数中均匀抽取一个，再查找第一个严格大于该整数的累计权重。

### 为什么成立

第 i 个区间包含的整数数量正好等于该项权重。每个整数被抽中的概率相同，落入各区间的概率就与对应权重成正比。

时间复杂度为 `初始化 O(n)，抽样 O(log n)`，辅助空间为 `O(n)`。

### 边界条件

使用从零开始的半开区间，二分要查严格大于抽样值的端点。整数抽样避免浮点端点舍入。

### Python 3

```python
from itertools import accumulate
from random import randrange
from bisect import bisect_right


class Solution:
    def __init__(self, w):
        self.ends = list(accumulate(w))

    def pickIndex(self):
        return bisect_right(self.ends, randrange(self.ends[-1]))
```

## C++ 与 Java 的实现细节

把权重变成一段段整数区间的长度，在总权重范围内等概率取一个整数，二分找到包含它的区间。取样不使用浮点数。构造和空间 O(n)，单次取样 O(log n)。

### C++

```cpp
class Solution {
    vector<int> sum;
    mt19937 rng{random_device{}()};

public:
    Solution(vector<int>& w) : sum(w.size()) {
        partial_sum(w.begin(), w.end(), sum.begin());
    }
    int pickIndex() {
        int k = uniform_int_distribution<int>(1, sum.back())(rng);
        return lower_bound(sum.begin(), sum.end(), k) - sum.begin();
    }
};
```

### Java

```java
class Solution {
    private final int[] sum;
    public Solution(int[] w) {
        sum = w.clone();
        for (int i = 1; i < sum.length; i++)
            sum[i] += sum[i - 1];
    }
    public int pickIndex() {
        int k = java.util.concurrent.ThreadLocalRandom.current().nextInt(sum[sum.length - 1]) + 1;
        int i = Arrays.binarySearch(sum, k);
        return i < 0 ? ~i : i;
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 3 组、Java 通过 2 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
