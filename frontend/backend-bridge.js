// Bridge script connecting frontend UI to FastAPI backend using Axios
(function(){
  const API_BASE = window.API_BASE || '';

  async function trainModel(fileId, target){
    const form = new FormData();
    form.append('file_id', fileId);
    form.append('target', target);
    const res = await axios.post(`${API_BASE}/train`, form);
    return res.data;
  }

  async function predict(fileId, modelName){
    const form = new FormData();
    form.append('file_id', fileId);
    form.append('model_name', modelName);
    const res = await axios.post(`${API_BASE}/predict`, form);
    return res.data;
  }

  async function explain(modelName, fileId, inputIndex=0){
    const form = new FormData();
    form.append('model_name', modelName);
    form.append('file_id', fileId);
    form.append('input_index', inputIndex);
    const res = await axios.post(`${API_BASE}/explain`, form);
    return res.data;
  }

  // expose to window for debugging and to be used by inline scripts
  window.InsightAI = {
    trainModel,
    predict,
    explain,
    API_BASE
  };
})();
