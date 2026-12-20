# 360. 有序转化数组

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-transformed-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../359/README.md) · [下一题](../361/README.md)

对有序数组应用给定的二次函数，按升序返回变换后的所有值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0360.Sort%20Transformed%20Array/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从抛物线区间的两端选极值

开口向上时在左右端点中取较大函数值，倒序填入结果。开口向下时取较小值，正序填入。每次只移除被选端点。

### 为什么成立

凸函数在闭区间内的最大值出现在端点，凹函数的最小值同理。移去一个端点后剩余输入仍有序，可以继续使用同一性质。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

二次项为零时函数为线性或常数，两端仍包含极值。

### Python 3

```python
class Solution:
    def sortTransformedArray(self, nums, a, b, c):
        def f(x):
            return (a * x + b) * x + c

        i, j = 0, len(nums) - 1
        ans = [0] * len(nums)
        for p in range(j, -1, -1) if a >= 0 else range(j + 1):
            x, y = f(nums[i]), f(nums[j])
            if (x >= y) == (a >= 0):
                ans[p] = x
                i += 1
            else:
                ans[p] = y
                j -= 1
        return ans
```

## C++ 与 Java 的实现细节

开口向上时区间最大值在两个端点之一，从后往前填答案。开口向下时改选较小端点，从前往后填。线性函数也满足端点极值条件。时间 O(n)，除输出外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> sortTransformedArray(vector<int>& nums, int a, int b, int c) {
        int n = nums.size(), l = 0, r = n - 1;
        vector<int> ans(n);
        for (int j = 0; j < n; j++) {
            int x = nums[l], y = nums[r];
            int u = (a * x + b) * x + c, v = (a * y + b) * y + c;
            bool takeLeft = a >= 0 ? u >= v : u <= v;
            ans[a >= 0 ? n - 1 - j : j] = takeLeft ? u : v;
            if (takeLeft)
                l++;
            else
                r--;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] sortTransformedArray(int[] nums, int a, int b, int c) {
        int n = nums.length, l = 0, r = n - 1;
        int[] ans = new int[n];
        for (int j = 0; j < n; j++) {
            int x = nums[l], y = nums[r];
            int u = (a * x + b) * x + c, v = (a * y + b) * y + c;
            boolean takeLeft = a >= 0 ? u >= v : u <= v;
            ans[a >= 0 ? n - 1 - j : j] = takeLeft ? u : v;
            if (takeLeft)
                l++;
            else
                r--;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 200 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
