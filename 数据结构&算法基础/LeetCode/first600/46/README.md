# 46. 全排列

中等 · 算法 · [原题](https://leetcode.cn/problems/permutations/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../45/README.md) · [下一题](../47/README.md)

给定互不相同的数字，列出所有排列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764029178/) | 26/26 | 0 ms | 100.00% | 19.5 MB | 12.80% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764169128/) | 26/26 | 0 ms | 100.00% | 10 MB | 99.78% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764169177/) | 26/26 | 0 ms | 100.00% | 44.9 MB | 42.09% |

</div>

## 交换一个候选到当前位置再递归

递归深度 start 表示前 start 个位置已经确定。依次把未使用区间中的每个值交换到 start，递归填下一位，返回后交换复原。

### 为什么成立

每个排列的当前位只有一种选择能与它匹配，对剩余位置重复这个推理，就得到覆盖全部排列且没有重复的搜索树。叶节点复制 n 个元素构成输出。

时间复杂度为 `O(n·n!)`，辅助空间为 `O(n) 不含输出`。

### 边界条件

加入结果时需要复制列表。若保存同一个可变列表的引用，最后所有结果都会被后续交换改写。

### Python 3

```python
class Solution:
    def permute(self, nums):
        result = []

        def visit(start):
            if start == len(nums):
                result.append(nums.copy())
                return
            for j in range(start, len(nums)):
                nums[start], nums[j] = nums[j], nums[start]
                visit(start + 1)
                nums[start], nums[j] = nums[j], nums[start]

        visit(0)
        return result
```

## C++ 与 Java 的实现细节

C++ 按字典序从最小排列枚举，Java 用交换回溯把当前位置依次固定为不同元素。完整输出需要 O(n·n!) 时间，Java 递归栈 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> permute(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> ans;
        do {
            ans.push_back(nums);
        } while (next_permutation(nums.begin(), nums.end()));
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void visit(int[] a, int i, List<List<Integer>> out) {
        if (i == a.length) {
            List<Integer> row = new ArrayList<>(a.length);
            for (int x : a) row.add(x);
            out.add(row);
            return;
        }
        for (int j = i; j < a.length; j++) {
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
            visit(a, i + 1, out);
            a[j] = a[i];
            a[i] = t;
        }
    }
    public List<List<Integer>> permute(int[] nums) {
        List<List<Integer>> out = new ArrayList<>();
        visit(nums, 0, out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
