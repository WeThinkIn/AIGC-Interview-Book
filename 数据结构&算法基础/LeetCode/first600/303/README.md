# 303. 区域和检索 - 数组不可变

简单 · 算法 · [原题](https://leetcode.cn/problems/range-sum-query-immutable/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../302/README.md) · [下一题](../304/README.md)

数组固定，支持任意闭区间的多次求和。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/range-sum-query-immutable/submissions/764043935/) | 15/15 | 4 ms | 57.31% | 22.5 MB | 33.99% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/range-sum-query-immutable/submissions/764158970/) | 15/15 | 3 ms | 74.87% | 22.3 MB | 64.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 多存一个空前缀

保存前 i 个元素的和，首项留给空前缀。查询时从前 right+1 个元素之和中减去前 left 个元素之和。

### 为什么成立

被减数与减数在左端点之前的贡献完全相同，相减只留下闭区间内的值。

时间复杂度为 `初始化 O(n)，查询 O(1)`，辅助空间为 `O(n)`。

### 边界条件

右端点计入区间，因此要使用后一位前缀。左端点为零也无需分支。

### Python 3 · 基础解

```python
from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums, initial=0))

    def sumRange(self, left, right):
        return self.sums[right + 1] - self.sums[left]
```

## 把空前缀放到数组末尾

按原下标保存包含当前位置的前缀和，最后追加一个零。区间查询用右端前缀减去左端前一项。

左端大于零时两次查询分别覆盖到右端和左端之前，差值就是区间和。左端为零时，Python 的负一下标正好指向追加的空前缀。

时间为 构建 O(n)，查询 O(1)，辅助空间为 O(n)。这种写法依赖 Python 的负下标语义，移植到其他语言时应改回首部补零。

### Python 3 · 对照解

```python
from itertools import accumulate


class NumArray:
    def __init__(self, nums):
        self.sums = list(accumulate(nums))
        self.sums.append(0)

    def sumRange(self, left, right):
        return self.sums[right] - self.sums[left - 1]
```

## C++ 与 Java 的实现细节

前缀和的第零项留空，闭区间和只需做一次减法。用 64 位保存累积和。构造 O(n)，单次查询 O(1)，空间 O(n)。

### C++

```cpp
class NumArray {
    vector<long long> prefix;

public:
    NumArray(vector<int>& nums) : prefix(nums.size() + 1) {
        for (int i = 0; i < nums.size(); i++)
            prefix[i + 1] = prefix[i] + nums[i];
    }
    int sumRange(int left, int right) {
        return prefix[right + 1] - prefix[left];
    }
};
```

### Java

```java
class NumArray {
    private final long[] prefix;
    public NumArray(int[] nums) {
        prefix = new long[nums.length + 1];
        for (int i = 0; i < nums.length; i++)
            prefix[i + 1] = prefix[i] + nums[i];
    }
    public int sumRange(int left, int right) {
        return (int) (prefix[right + 1] - prefix[left]);
    }
}
```

## 本地复核

基础解 通过 1 + 75 组、对照解 通过 1 + 75 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
