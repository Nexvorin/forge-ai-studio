const { contextBridge, ipcRenderer, webUtils } = require('electron')

ipcRenderer.on('studio:queue',()=>window.dispatchEvent(new Event('forge-queue')))

contextBridge.exposeInMainWorld('forge', {
  appearance: values=>ipcRenderer.invoke('studio:appearance',values),
  ready: rect=>ipcRenderer.invoke('studio:ready',rect),
  replay: rect=>ipcRenderer.invoke('studio:replay',rect),
  allowCamera: ()=>navigator.userActivation.isActive ? ipcRenderer.invoke('studio:camera') : Promise.resolve(false),
  setLanguage: language => ipcRenderer.invoke('studio:language', language),
  pick: kind => ipcRenderer.invoke('files:pick', kind),
  path: file => webUtils.getPathForFile(file),
  reveal: path => ipcRenderer.invoke('files:reveal', path),
  saveText: (name, text) => ipcRenderer.invoke('files:save', name, text),
})
