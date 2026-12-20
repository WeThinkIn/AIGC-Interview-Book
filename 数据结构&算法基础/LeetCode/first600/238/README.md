# 238. 除了自身以外数组的乘积

中等 · 算法 · [原题](https://leetcode.cn/problems/product-of-array-except-self/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../237/README.md) · [下一题](../239/README.md)

对每个位置求其他元素的乘积，不使用除法。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764027537/) | 25/25 | 23 ms | 74.50% | 25.1 MB | 69.79% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 将左右两侧的积相乘

第一次从左向右，把当前位置之前的乘积写进输出数组。第二次从右向左，用一个变量保存严格位于当前位置右边的乘积。先相乘，再把当前元素加入后缀。

### 为什么成立

左右两段互不重叠，它们的并集恰为除当前项之外的全部位置。空段乘积为 1，两个端点自然适用。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

遇到一个或多个零都无需特判。后缀变量若提前更新，会把本应排除的元素乘进答案。

### Python 3

```python
class Solution:
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        result = [1] * len(nums)
        for i in range(1, len(nums)):
            result[i] = result[i - 1] * nums[i - 1]
        suffix = 1
        for i in range(len(nums) - 1, -1, -1):
            result[i] *= suffix
            suffix *= nums[i]
        return result
```

## C++ 与 Java 的实现细节

从左向右在结果数组写入开区间前缀积，再反向乘上后缀积。无需除法，输入含零也适用。时间 O(n)，不计输出空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> out(n);
        int prod = 1;
        for (int i = 0; i < n; i++) {
            out[i] = prod;
            prod *= nums[i];
        }
        prod = 1;
        for (int i = n - 1; i >= 0; i--) {
            out[i] *= prod;
            prod *= nums[i];
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public int[] productExceptSelf(int[] nums) {
        int n = nums.length;
        int[] out = new int[n];
        int prod = 1;
        for (int i = 0; i < n; i++) {
            out[i] = prod;
            prod *= nums[i];
        }
        prod = 1;
        for (int i = n - 1; i >= 0; i--) {
            out[i] *= prod;
            prod *= nums[i];
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 10 组、Java 通过 2 + 10 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
